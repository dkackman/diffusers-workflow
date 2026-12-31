from unittest.mock import patch, MagicMock
import pytest
import torch
import numpy as np
from PIL import Image


def _make_test_image(width=640, height=480):
    """Create a simple test image."""
    return Image.new("RGB", (width, height), color=(128, 64, 32))


def _make_batch_encoding(data):
    """Create a MagicMock that behaves like a BatchEncoding (dict-like + .to())."""
    mock = MagicMock()
    mock.__getitem__ = lambda self, key: data[key]
    mock.__contains__ = lambda self, key: key in data
    mock.to.return_value = mock
    return mock


class TestSegmentImage:
    """Test segment_image function with mocked models."""

    @patch("dw.tasks.segment.Sam2Model")
    @patch("dw.tasks.segment.Sam2Processor")
    @patch("dw.tasks.segment.AutoModelForZeroShotObjectDetection")
    @patch("dw.tasks.segment.AutoProcessor")
    def test_returns_pil_image_mode_l(
        self, mock_auto_proc, mock_auto_model, mock_sam_proc, mock_sam_model
    ):
        """segment_image should return a grayscale PIL Image."""
        from dw.tasks.segment import segment_image

        mock_processor_instance = MagicMock()
        mock_auto_proc.from_pretrained.return_value = mock_processor_instance
        dino_inputs = _make_batch_encoding({"input_ids": torch.zeros(1, 10)})
        mock_processor_instance.return_value = dino_inputs
        mock_processor_instance.post_process_grounded_object_detection.return_value = [
            {
                "boxes": torch.tensor([[100.0, 100.0, 300.0, 300.0]]),
                "scores": torch.tensor([0.9]),
                "labels": ["dog"],
            }
        ]

        mock_model_instance = MagicMock()
        mock_auto_model.from_pretrained.return_value = mock_model_instance
        mock_model_instance.to.return_value = mock_model_instance
        mock_model_instance.return_value = MagicMock()

        mock_sam_proc_instance = MagicMock()
        mock_sam_proc.from_pretrained.return_value = mock_sam_proc_instance
        sam_inputs = _make_batch_encoding(
            {
                "pixel_values": torch.zeros(1, 3, 256, 256),
                "input_boxes": torch.tensor([[[100.0, 100.0, 300.0, 300.0]]]),
                "original_sizes": torch.tensor([[480, 640]]),
            }
        )
        mock_sam_proc_instance.return_value = sam_inputs

        mock_sam_model_instance = MagicMock()
        mock_sam_model.from_pretrained.return_value = mock_sam_model_instance
        mock_sam_model_instance.to.return_value = mock_sam_model_instance
        mask_tensor = torch.zeros(1, 1, 3, 480, 640)
        mask_tensor[0, 0, 0, 100:300, 100:300] = 1.0
        mock_sam_model_instance.return_value = MagicMock(
            pred_masks=mask_tensor, iou_scores=torch.ones(1, 1, 1)
        )

        post_mask = torch.zeros(1, 1, 480, 640)
        post_mask[0, 0, 100:300, 100:300] = 1.0
        mock_sam_proc_instance.post_process_masks.return_value = [post_mask]

        image = _make_test_image()
        result = segment_image(image, "dog")

        args, kwargs = mock_sam_proc_instance.post_process_masks.call_args
        assert len(args) == 2 and not kwargs

        assert isinstance(result, Image.Image)
        assert result.mode == "L"
        assert result.size == (640, 480)

    @patch("dw.tasks.segment.Sam2Model")
    @patch("dw.tasks.segment.Sam2Processor")
    @patch("dw.tasks.segment.AutoModelForZeroShotObjectDetection")
    @patch("dw.tasks.segment.AutoProcessor")
    def test_no_detections_returns_black_mask(
        self, mock_auto_proc, mock_auto_model, mock_sam_proc, mock_sam_model
    ):
        """When nothing is detected, return an all-black mask."""
        from dw.tasks.segment import segment_image

        mock_processor_instance = MagicMock()
        mock_auto_proc.from_pretrained.return_value = mock_processor_instance
        dino_inputs = _make_batch_encoding({"input_ids": torch.zeros(1, 10)})
        mock_processor_instance.return_value = dino_inputs
        mock_processor_instance.post_process_grounded_object_detection.return_value = [
            {
                "boxes": torch.zeros(0, 4),
                "scores": torch.zeros(0),
                "labels": [],
            }
        ]

        mock_model_instance = MagicMock()
        mock_auto_model.from_pretrained.return_value = mock_model_instance
        mock_model_instance.to.return_value = mock_model_instance
        mock_model_instance.return_value = MagicMock()

        image = _make_test_image()
        result = segment_image(image, "nonexistent_object")

        assert isinstance(result, Image.Image)
        assert result.mode == "L"
        arr = np.array(result)
        assert arr.max() == 0

    @patch("dw.tasks.segment.Sam2Model")
    @patch("dw.tasks.segment.Sam2Processor")
    @patch("dw.tasks.segment.AutoModelForZeroShotObjectDetection")
    @patch("dw.tasks.segment.AutoProcessor")
    def test_invert_flag(
        self, mock_auto_proc, mock_auto_model, mock_sam_proc, mock_sam_model
    ):
        """When invert=True, mask should be inverted."""
        from dw.tasks.segment import segment_image

        mock_processor_instance = MagicMock()
        mock_auto_proc.from_pretrained.return_value = mock_processor_instance
        dino_inputs = _make_batch_encoding({"input_ids": torch.zeros(1, 10)})
        mock_processor_instance.return_value = dino_inputs
        mock_processor_instance.post_process_grounded_object_detection.return_value = [
            {
                "boxes": torch.zeros(0, 4),
                "scores": torch.zeros(0),
                "labels": [],
            }
        ]

        mock_model_instance = MagicMock()
        mock_auto_model.from_pretrained.return_value = mock_model_instance
        mock_model_instance.to.return_value = mock_model_instance
        mock_model_instance.return_value = MagicMock()

        image = _make_test_image()
        result = segment_image(image, "nonexistent_object", invert=True)

        assert isinstance(result, Image.Image)
        arr = np.array(result)
        assert arr.min() == 255


class TestSegmentTaskRegistration:
    def test_segment_command_registered(self):
        from dw.tasks.task import _COMMAND_REGISTRY

        assert "segment" in _COMMAND_REGISTRY


class TestSegmentWithRealSam2Processor:
    """The mocked tests above hand segment_image a dict with whatever keys
    they are told to - which is how a SAM v1 key ('reshaped_input_sizes')
    survived in the code while every real run raised KeyError. This one
    builds the real processor offline and fakes only the models."""

    @patch("dw.tasks.segment.Sam2Model")
    @patch("dw.tasks.segment.Sam2Processor")
    @patch("dw.tasks.segment.AutoModelForZeroShotObjectDetection")
    @patch("dw.tasks.segment.AutoProcessor")
    def test_masks_come_back_at_the_image_size(
        self, mock_auto_proc, mock_auto_model, mock_sam_proc, mock_sam_model
    ):
        from transformers import Sam2ImageProcessor
        from transformers import Sam2Processor as RealSam2Processor

        from dw.tasks.segment import segment_image

        dino = MagicMock()
        mock_auto_proc.from_pretrained.return_value = dino
        dino.return_value = _make_batch_encoding({"input_ids": torch.zeros(1, 10)})
        dino.post_process_grounded_object_detection.return_value = [
            {
                "boxes": torch.tensor([[100.0, 100.0, 300.0, 300.0]]),
                "scores": torch.tensor([0.9]),
                "labels": ["dog"],
            }
        ]
        dino_model = MagicMock()
        mock_auto_model.from_pretrained.return_value = dino_model
        dino_model.to.return_value = dino_model

        mock_sam_proc.from_pretrained.return_value = RealSam2Processor(
            image_processor=Sam2ImageProcessor()
        )
        sam_model = MagicMock()
        mock_sam_model.from_pretrained.return_value = sam_model
        sam_model.to.return_value = sam_model
        # SAM2's low-res mask logits: (batch, boxes, masks, 256, 256)
        logits = torch.full((1, 1, 3, 256, 256), -10.0)
        logits[..., 64:128, 64:128] = 10.0
        sam_model.return_value = MagicMock(
            pred_masks=logits, iou_scores=torch.tensor([[[0.7, 0.9, 0.8]]])
        )

        result = segment_image(_make_test_image(), "dog")

        assert result.mode == "L"
        assert result.size == (640, 480)
        assert np.array(result).max() == 255

    @patch("dw.tasks.segment.Sam2Model")
    @patch("dw.tasks.segment.Sam2Processor")
    @patch("dw.tasks.segment.AutoModelForZeroShotObjectDetection")
    @patch("dw.tasks.segment.AutoProcessor")
    def test_each_box_takes_its_best_rated_candidate(
        self, mock_auto_proc, mock_auto_model, mock_sam_proc, mock_sam_model
    ):
        """SAM2 returns three candidates per box; the first is often a part of
        the object (the docs cup's body without its lid, #974). The mask is
        the union of each box's highest-iou candidate."""
        from dw.tasks.segment import segment_image

        dino = MagicMock()
        mock_auto_proc.from_pretrained.return_value = dino
        dino.return_value = _make_batch_encoding({"input_ids": torch.zeros(1, 10)})
        dino.post_process_grounded_object_detection.return_value = [
            {
                "boxes": torch.tensor([[0.0, 0.0, 100.0, 100.0]] * 2),
                "scores": torch.tensor([0.9, 0.8]),
                "labels": ["cup", "cup"],
            }
        ]
        dino_model = MagicMock()
        mock_auto_model.from_pretrained.return_value = dino_model
        dino_model.to.return_value = dino_model

        sam_proc = MagicMock()
        mock_sam_proc.from_pretrained.return_value = sam_proc
        sam_proc.return_value = _make_batch_encoding(
            {"original_sizes": torch.tensor([[480, 640]])}
        )
        sam_model = MagicMock()
        mock_sam_model.from_pretrained.return_value = sam_model
        sam_model.to.return_value = sam_model
        sam_model.return_value = MagicMock(
            pred_masks=torch.zeros(1, 2, 3, 256, 256),
            iou_scores=torch.tensor([[[0.74, 0.99, 0.98], [0.5, 0.6, 0.9]]]),
        )
        # Each candidate marks its own column band, so the result names which
        # candidates were taken
        post = torch.zeros(2, 3, 480, 640)
        for box in range(2):
            for k in range(3):
                col = (box * 3 + k) * 100
                post[box, k, :, col : col + 100] = 1.0
        sam_proc.post_process_masks.return_value = [post]

        mask = np.array(segment_image(_make_test_image(), "cup"))

        taken = [band for band in range(6) if mask[0, band * 100] == 255]
        assert taken == [1, 5]


class TestGroundingDinoQuery:
    """GroundingDINO only scores a query written its way - lowercase, each
    phrase ending in a period. 'cat' found nothing in a photo of a cat (max
    score 0.20 under the 0.3 threshold); 'cat.' found it, on CPU and MPS."""

    @patch("dw.tasks.segment.AutoModelForZeroShotObjectDetection")
    @patch("dw.tasks.segment.AutoProcessor")
    def _query_for(self, prompt, mock_auto_proc, mock_auto_model):
        from dw.tasks.segment import segment_image

        dino = MagicMock()
        mock_auto_proc.from_pretrained.return_value = dino
        dino.return_value = _make_batch_encoding({"input_ids": torch.zeros(1, 10)})
        dino.post_process_grounded_object_detection.return_value = [
            {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": []}
        ]
        model = MagicMock()
        mock_auto_model.from_pretrained.return_value = model
        model.to.return_value = model

        segment_image(_make_test_image(), prompt)

        return dino.call_args.kwargs["text"]

    def test_a_bare_noun_gets_its_period(self):
        assert self._query_for("cat") == "cat."

    def test_case_and_whitespace_are_normalized(self):
        assert self._query_for("  A Red Car ") == "a red car."

    def test_a_query_already_in_form_is_unchanged(self):
        assert self._query_for("a cat. a dog.") == "a cat. a dog."


def _capture_events(monkeypatch):
    from dw import events

    seen = []
    context = events.RunContext()
    context.emit = lambda event, **data: seen.append((event, data))
    monkeypatch.setattr(events, "get_context", lambda: context)
    return seen


class TestSegmentReport:
    """#2354: the command says what it matched; a mask alone says nothing."""

    def _run(self, monkeypatch, prompt, labels, scores, image=None):
        from dw.tasks.task import _COMMAND_REGISTRY

        seen = _capture_events(monkeypatch)
        boxes = torch.tensor([[100.0, 100.0, 300.0, 300.0]] * len(labels)).reshape(
            -1, 4
        )
        found = {"boxes": boxes, "scores": torch.tensor(scores), "labels": labels}
        sam_proc, sam_model = MagicMock(), MagicMock()
        sam_proc.return_value = _make_batch_encoding(
            {"original_sizes": torch.tensor([[480, 640]])}
        )
        post = torch.zeros(len(labels), 3, 480, 640)
        post[:, :, :, :320] = 1.0
        sam_proc.post_process_masks.return_value = [post]
        sam_model.return_value = MagicMock(iou_scores=torch.ones(1, len(labels), 3))
        task = MagicMock()
        task.device_for.return_value = "cpu"
        with (
            patch("dw.tasks.segment.detect_boxes", return_value=found),
            patch("dw.tasks.segment.cached_model", return_value=(sam_proc, sam_model)),
        ):
            _COMMAND_REGISTRY["segment"](
                task,
                {"image": image or _make_test_image(), "prompt": prompt},
                {},
            )
        logs = [data for event, data in seen if event == "log"]
        warnings = [data for event, data in seen if event == "warning"]
        return logs, warnings

    def test_the_log_carries_labels_scores_and_mask_share(self, monkeypatch):
        logs, warnings = self._run(
            monkeypatch, "billhook blade", ["billhook blade"], [0.69]
        )
        assert len(logs) == 1
        assert logs[0]["boxes"] == 1
        assert logs[0]["detections"][0]["label"] == "billhook blade"
        assert logs[0]["detections"][0]["score"] == 0.69
        assert logs[0]["mask_share"] == 0.5
        assert warnings == []

    def test_nothing_found_is_logged(self, monkeypatch):
        logs, warnings = self._run(monkeypatch, "billhook", [], [])
        assert logs[0]["boxes"] == 0
        assert logs[0]["mask_share"] == 0
        assert warnings == []

    @pytest.mark.parametrize(
        "prompt,label,score",
        [("billhook blade", "blade", 0.9), ("cat", "cat", 0.32)],
    )
    def test_a_doubtful_match_warns(self, monkeypatch, prompt, label, score):
        _, warnings = self._run(monkeypatch, prompt, [label], [score])
        assert [w["kind"] for w in warnings] == ["doubtful_match"]

    @pytest.mark.parametrize(
        "prompt,label",
        [("the red cup", "red cup"), ("t-shirt", "t - shirt"), ("cat. dog.", "dog")],
    )
    def test_a_whole_phrase_does_not_warn(self, monkeypatch, prompt, label):
        _, warnings = self._run(monkeypatch, prompt, [label], [0.9])
        assert warnings == []
