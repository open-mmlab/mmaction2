# Copyright (c) OpenMMLab. All rights reserved.
import platform

import decord
import numpy as np
import pytest

from mmaction.structures import ActionDataSample
from mmaction.visualization import ActionVisualizer


@pytest.mark.skipif(platform.system() == 'Windows', reason='Windows mem limit')
def test_visualizer():
    video = decord.VideoReader('./demo/demo.mp4')
    video = video.get_batch(range(32)).asnumpy()

    data_sample = ActionDataSample()
    data_sample.set_gt_label(2)

    vis = ActionVisualizer()
    vis.add_datasample('demo', video)
    vis.add_datasample('demo', video, data_sample)
    vis.add_datasample('demo', video, data_sample, step=1)
    return


@pytest.mark.parametrize('scores,draw_score,expected_label', [
    ([0.25, 0.75], True, '1, 0.75 (walking)'),
    ([0.25, 0.75], False, '1 (walking)'),
    (None, True, '1 (walking)'),
    ({
        'rgb': [0.25, 0.75]
    }, True, '1 (walking)'),
])
def test_visualizer_draws_prediction(monkeypatch, scores, draw_score,
                                     expected_label):
    sample = ActionDataSample().set_pred_label(1)
    if scores is not None:
        sample.set_pred_score(scores)

    video = np.zeros((1, 224, 224, 3), dtype=np.uint8)
    visualizer = ActionVisualizer()
    visualizer.dataset_meta = {'classes': ['standing', 'walking']}
    overlays = []
    monkeypatch.setattr(visualizer, 'draw_texts',
                        lambda text, **kwargs: overlays.append(text))
    visualizer.add_datasample('demo', video, sample, draw_score=draw_score)

    assert overlays == [
        'Frame 0 of total 1 frames\nPrediction: ' + expected_label
    ]
