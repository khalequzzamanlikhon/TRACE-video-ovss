"""DEVA baseline (Cheng et al., ICCV 2023, "Tracking Anything with Decoupled Video Segmentation").

Needs the DEVA repository (README, "DEVA baseline") on PYTHONPATH. DEVA is run on top of the saved per-frame predictions of each image model, the same input TRACE gets:
  per-frame class map -> segments (stuff class: one segment per class, thing class: connected components;
  segments under --min_area pixels at DEVA resolution are dropped, as in TRACE's mask filter)
  -> DEVA online or semi-online propagation, official DEVA-propagation.pth weights and the settings of the
     official VIPSeg command (size 480, chunk 4, detection every 5 frames, 3 voting frames);
     the reported runs add --amp, and KITTI-STEP uses --size 375 to fit into 24 GB, see scripts/run_deva.sh
  -> every DEVA object takes the majority class of the detections merged into it (DEVA's own vote);
     pixels DEVA leaves as background keep the per-frame class.
Writes results/<name>/{preds/<seq>/<frame>.png, metrics.json} in the format of fusion.py, so that
tools/eval_tc.py works unchanged.

  PYTHONPATH=.:third_party/DEVA python pipeline/deva.py --model third_party/DEVA/saves/DEVA-propagation.pth \
      --dataset camvid --split val --src results/camvid_val__trk2__perframe \
      --name camvid_val__deva__online --mode online --chunk_size 4 --amp
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torchvision import transforms
from torchvision.transforms import InterpolationMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tovss.data import build_dataset                        # noqa: E402
from tovss.metrics import ConfusionMIoU, video_consistency  # noqa: E402

from deva.inference.eval_args import add_common_eval_args, get_model_and_config  # noqa: E402
from deva.inference.inference_core import DEVAInferenceCore                       # noqa: E402
from deva.inference.object_info import ObjectInfo                                # noqa: E402
from deva.inference.frame_utils import FrameInfo                                 # noqa: E402
from deva.dataset.utils import im_normalization                                  # noqa: E402

THINGS = {
    'kitti_step': {'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle'},
    'camvid': {'car', 'pedestrian', 'bicyclist'},
}


def to_segments(cls_map, classes, things, min_area):
    """cls_map (h,w) int64 numpy -> id mask (h,w) int32 with ids 1..N and a list of ObjectInfo."""
    ids = np.zeros(cls_map.shape, np.int32)
    infos, nxt = [], 1
    for c in np.unique(cls_map):
        if c >= len(classes):
            continue
        m = cls_map == c
        isthing = classes[c] in things
        if isthing:
            lab, n = ndimage.label(m, structure=np.ones((3, 3)))
            comps = [lab == k for k in range(1, n + 1)]
        else:
            comps = [m]
        for cm in comps:
            if cm.sum() < min_area:
                continue
            ids[cm] = nxt
            infos.append(ObjectInfo(id=nxt, category_id=int(c), isthing=isthing))
            nxt += 1
    return ids, infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--src', required=True, help='per-frame experiment dir with preds/<seq>/<frame>.png')
    ap.add_argument('--name', required=True)
    ap.add_argument('--mode', required=True, choices=['online', 'semionline'])
    ap.add_argument('--save_root', default='results')
    ap.add_argument('--min_area', type=int, default=100)
    ap.add_argument('--detection_every', type=int, default=5)
    ap.add_argument('--num_voting_frames', type=int, default=3)
    ap.add_argument('--max_missed_detection_count', type=int, default=5)
    ap.add_argument('--max_num_objects', type=int, default=-1)
    ap.add_argument('--seqs', default=None, help='comma list, for smoke tests only (no metrics.json)')
    add_common_eval_args(ap)
    network, config, a = get_model_and_config(ap)
    torch.autograd.set_grad_enabled(False)

    ds = build_dataset(a.dataset, a.split)
    if a.seqs:
        keep = set(a.seqs.split(','))
        ds.sequences = [s for s in ds.sequences if s[0] in keep]
    C, things = len(ds.classes), THINGS[a.dataset]
    im_tf = transforms.Compose([transforms.ToTensor(), im_normalization,
                                transforms.Resize(a.size, interpolation=InterpolationMode.BILINEAR, antialias=True)])
    mi, vcs = ConfusionMIoU(C, ds.ignore_index), []
    stats = {'frames': 0, 'time': 0.0, 'objects_in': [], 'bg_frac': []}
    torch.cuda.reset_peak_memory_stats()
    # --amp: mixed precision exactly as DEVA's own evaluation scripts (with torch.cuda.amp.autocast(enabled=args.amp)).
    # Off by default, scripts/run_deva.sh turns it on. Entered once here instead of re-indenting the loop.
    torch.cuda.amp.autocast(enabled=a.amp).__enter__()
    for seq, frames in ds.sequences:
        n = len(frames)
        config['enable_long_term_count_usage'] = (
            config['enable_long_term'] and
            (n / (config['max_mid_term_frames'] - config['min_mid_term_frames']) * config['num_prototypes'])
            >= config['max_long_term_elements'])
        proc = DEVAInferenceCore(network, config=config)
        proc.enabled_long_id()
        pf_maps, out = [], {}

        def emit(ti, prob):
            H, W = pf_maps[ti].shape
            prob = F.interpolate(prob.unsqueeze(1).float(), (H, W), mode='bilinear', align_corners=False)[:, 0]
            tmp = torch.argmax(prob, dim=0).cpu().numpy()
            lut = np.full(int(tmp.max()) + 1, 255, np.uint8)
            for tid, obj in proc.object_manager.tmp_id_to_obj.items():
                cat = obj.vote_category_id()
                if tid < len(lut) and cat is not None:
                    lut[tid] = cat
            pred = lut[tmp]
            bg = pred == 255
            pred[bg] = pf_maps[ti][bg]
            stats['bg_frac'].append(float(bg.mean()))
            out[ti] = pred

        t0 = time.time()
        next_vote = a.num_voting_frames - 1
        for ti, f in enumerate(frames):
            pf = np.array(Image.open(os.path.join(a.src, 'preds', seq, f['name'] + '.png'))).astype(np.int64)
            pf_maps.append(pf.astype(np.uint8))
            img = im_tf(Image.open(f['img_path']).convert('RGB')).cuda()
            h, w = img.shape[1:]
            small = F.interpolate(torch.from_numpy(pf)[None, None].float(), (h, w), mode='nearest')[0, 0]
            ids, infos = to_segments(small.long().numpy(), ds.classes, things, a.min_area)
            stats['objects_in'].append(len(infos))
            mask = torch.from_numpy(ids).cuda()
            end = ti == n - 1
            if a.mode == 'online':
                if ti % a.detection_every == 0:
                    prob = proc.incorporate_detection(img, mask, infos)
                else:
                    prob = proc.step(img, None, None, end=end)
                emit(ti, prob)
            else:   # semi-online, following evaluation/eval_with_detections.py
                if ti + a.num_voting_frames > next_vote:
                    proc.add_to_temporary_buffer(FrameInfo(img, mask, infos, ti, {
                        'frame': [f['name']], 'save': [True], 'shape': None, 'path_to_image': [f['img_path']]}))
                    if ti == next_vote:
                        first = proc.frame_buffer[0]
                        _, vmask, vinfo = proc.vote_in_temporary_buffer(keyframe_selection='first')
                        prob = proc.incorporate_detection(first.image, vmask, vinfo)
                        emit(first.ti, prob)
                        next_vote += a.detection_every
                        if next_vote >= n:
                            next_vote = n + a.num_voting_frames
                        for fi in proc.frame_buffer[1:]:
                            prob = proc.step(fi.image, None, None, end=(fi.ti == n - 1))
                            emit(fi.ti, prob)
                        proc.clear_buffer()
                else:
                    prob = proc.step(img, None, None, end=end)
                    emit(ti, prob)
        # frames still in the buffer at the end of a short video (never voted): propagate them
        if proc.frame_buffer:
            for fi in proc.frame_buffer:
                prob = proc.step(fi.image, None, None, end=(fi.ti == n - 1))
                emit(fi.ti, prob)
            proc.clear_buffer()
        torch.cuda.synchronize()
        stats['time'] += time.time() - t0
        stats['frames'] += n
        assert sorted(out) == list(range(n)), f'missing outputs in {seq}'

        preds = [out[i] for i in range(n)]
        gts = [ds.load_gt(f) if f['gt_path'] else None for f in frames]
        for p, g in zip(preds, gts):
            if g is not None:
                mi.update(p, g)
        pd = os.path.join(a.save_root, a.name, 'preds', seq)
        os.makedirs(pd, exist_ok=True)
        for p, f in zip(preds, frames):
            Image.fromarray(p).save(os.path.join(pd, f['name'] + '.png'))
        for s0 in range(0, n - 7):
            if all(g is not None for g in gts[s0:s0 + 8]):
                vc, vcc = video_consistency(preds[s0:s0 + 8], gts[s0:s0 + 8], 8, ds.ignore_index)
                if not np.isnan(vc):
                    vcs.append((vc, vcc))
        print(f'seq {seq} done: {n} frames, {np.mean(stats["objects_in"][-n:]):.1f} segments/frame in, '
              f'bg {np.mean(stats["bg_frac"][-n:]):.3f}, {stats["time"]:.0f}s total, '
              f'peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB', flush=True)
        del proc
        torch.cuda.empty_cache()

    r = mi.result()
    res = {'mIoU': r['mIoU'], 'VC8': float(np.mean([x[0] for x in vcs]) * 100) if vcs else None,
           'VCc8': float(np.mean([x[1] for x in vcs]) * 100) if vcs else None,
           'fps': stats['frames'] / stats['time'], 'peak_gb': torch.cuda.max_memory_allocated() / 2**30,
           'segments_per_frame': float(np.mean(stats['objects_in'])), 'bg_frac': float(np.mean(stats['bg_frac']))}
    print(json.dumps({k: round(v, 3) for k, v in res.items()}), flush=True)
    if a.seqs:
        return
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'pipeline', 'tovss', 'tools'],
                                capture_output=True, text=True).stdout.strip())
    deva = {k: config[k] for k in ('size', 'chunk_size', 'amp', 'mem_every', 'top_k', 'max_mid_term_frames',
                                   'min_mid_term_frames', 'max_long_term_elements', 'num_prototypes',
                                   'enable_long_term', 'detection_every', 'num_voting_frames',
                                   'max_missed_detection_count', 'max_num_objects', 'min_area')}
    json.dump({'exp': a.name, 'dataset': a.dataset, 'split': a.split, 'stride': 1,
               'seqs': [s for s, _ in ds.sequences], 'cfg': {'name': a.name, 'method': 'deva', 'mode': a.mode,
                                                            'src': a.src, 'deva': deva},
               'mIoU': r['mIoU'], 'per_class': dict(zip(ds.classes, r['per_class'])),
               'VC': {'8': res['VC8']}, 'VCc': {'8': res['VCc8']}, 'runtime': res,
               'git': git, 'git_dirty': dirty},
              open(os.path.join(a.save_root, a.name, 'metrics.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()
