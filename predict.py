import argparse
from pathlib import Path

from mmdet.apis import inference_detector, init_detector
from mmdet.registry import VISUALIZERS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--output', type=Path, default=Path('prediction.png'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    model = init_detector(
        str(root / 'configs/SICNet_VisDrone.py'), str(root / 'SICNet_VisDrone.pth'),
        device=args.device, palette='random',
    )
    result = inference_detector(model, args.image)
    visualizer = VISUALIZERS.build(model.cfg.visualizer)
    visualizer.dataset_meta = model.dataset_meta

    import mmcv

    image = mmcv.imread(args.image, channel_order='rgb')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    visualizer.add_datasample(
        args.image, image, data_sample=result, draw_gt=False,
        pred_score_thr=args.conf, out_file=str(args.output),
    )


if __name__ == '__main__':
    main()
