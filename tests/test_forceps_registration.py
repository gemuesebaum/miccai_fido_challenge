import numpy as np

from fido_pipeline.keypoint_registration import ForcepsAnchorDefiner, MaskPCAAxisEstimator
from fido_pipeline.keypoint_registration.results import KeypointResult


def keypoints(*, junction=True, tips=2):
    heatmap = np.zeros((2, 64, 64), np.float32)
    tip_points = [np.array([20.0, 10.0]), np.array([40.0, 10.0])][:tips]
    for x, y in tip_points:
        heatmap[0, int(y), int(x)] = .9
    junction_points = [np.array([30.0, 20.0])] if junction else []
    if junction:
        heatmap[1, 20, 30] = .95
    return KeypointResult(
        heatmap, np.ones(2), ("tip", "junction"),
        {"tip": tip_points, "junction": junction_points},
    )


def test_forceps_junction_anchor():
    result = ForcepsAnchorDefiner("junction").define(keypoints(), np.ones((64, 64)))
    assert result.success
    np.testing.assert_allclose(result.point, (30, 20))


def test_forceps_tip_mean_fallback_requires_and_averages_two_tips():
    result = ForcepsAnchorDefiner("tip_mean").define(keypoints(), np.ones((64, 64)))
    assert result.success
    np.testing.assert_allclose(result.point, (30, 10))
    failed = ForcepsAnchorDefiner("tip_mean").define(keypoints(tips=1), np.ones((64, 64)))
    assert not failed.success


def test_center_of_mass_anchor_is_not_available():
    import pytest
    for strategy in ("center_of_mass", "auto"):
        with pytest.raises(ValueError):
            ForcepsAnchorDefiner(strategy).define(keypoints(), np.ones((64, 64)))


def test_mask_pca_axis_uses_disconnected_forceps_foreground():
    mask = np.zeros((64, 64), bool)
    mask[15:55, 28:33] = True
    mask[8:20, 18:27] = True
    mask[8:20, 34:43] = True
    result = MaskPCAAxisEstimator(erosion_radius_px=0).estimate(mask, np.array([30.0, 10.0]))
    assert len(result.path) == int(mask.sum())
    assert result.direction[1] < -.9
    np.testing.assert_allclose(np.linalg.norm(result.direction), 1.0)


def cached_modality(mask, value, *, oct_modality=False):
    from types import SimpleNamespace
    from fido_pipeline.keypoint_registration.pipeline import PrecomputedModality

    diagnostics = {}
    if oct_modality:
        diagnostics = {"native_mask": np.fliplr(mask), "resample_scale_xy": np.ones(2)}
    return PrecomputedModality(
        SimpleNamespace(source_to_mask=np.eye(3)), mask, value, diagnostics,
    )


def test_cf_extreme_follows_junction_to_tips_and_stays_on_mask():
    from fido_pipeline.keypoint_registration.forceps.geometry import modality_geometry

    mask = np.zeros((64, 64), bool)
    mask[5:55, 28:33] = True
    result = modality_geometry(cached_modality(mask, keypoints()), "cf", "mask_extreme", MaskPCAAxisEstimator())
    assert result.tip.success
    np.testing.assert_allclose(result.tip.point, (30, 5))
    assert result.ray.direction[1] < -.99
    assert mask[tuple(result.tip.point.astype(int)[::-1])]


def test_oct_extreme_ignores_predicted_tips_and_uses_left_boundary():
    from fido_pipeline.keypoint_registration.forceps.geometry import modality_geometry

    mask = np.zeros((64, 64), bool)
    mask[28:33, 5:55] = True
    result = modality_geometry(
        cached_modality(mask, keypoints(junction=False, tips=0), oct_modality=True),
        "oct", "mask_extreme", MaskPCAAxisEstimator(),
    )
    np.testing.assert_allclose(result.tip.point, (5, 30))
    assert result.diagnostics["axis_direction_source"] == "oct_boundary_left"


def test_boundary_direction_is_independent_of_pca_sign_and_handles_two_preferred_exits():
    from fido_pipeline.keypoint_registration.forceps.geometry import boundary_tip_direction

    direction = np.array([1., -1.]) / np.sqrt(2)
    for sign in (1, -1):
        ray, edge = boundary_tip_direction(np.array([20., 10.]), sign * direction, (64, 64))
        assert edge == "top"
        np.testing.assert_allclose(ray, direction)






def test_oct_junction_is_resized_and_flipped_before_axis_alignment():
    from fido_pipeline.keypoint_registration.forceps.geometry import modality_geometry

    mask = np.zeros((256, 64), bool)
    mask[20:220, 28:35] = True
    cached = cached_modality(mask, keypoints(), oct_modality=True)
    cached.diagnostics["native_mask"] = np.fliplr(mask[::4])
    cached.diagnostics["resample_scale_xy"] = np.array([1., 4.])
    result = modality_geometry(cached, "oct", "tip_mean", MaskPCAAxisEstimator())
    np.testing.assert_allclose(result.diagnostics["working_junction"], (33, 80))
    np.testing.assert_allclose(result.tip.point, (33, 40))
    assert result.diagnostics["axis_direction_source"] == "junction_to_tips"
    assert result.ray.direction[1] < -.99




def test_scale_and_rotation_search_recovers_a_known_fixed_anchor_transform():
    import cv2
    from types import SimpleNamespace
    from fido_pipeline.keypoint_registration.registration import TipAxisTverskyRegistrar

    mask = np.zeros((128, 128), np.uint8)
    mask[20:90, 45:55] = 1
    anchor = np.array([50., 20.])
    angle = np.radians(4)
    linear = 1.2 * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    expected = np.eye(3)
    expected[:2, :2] = linear
    expected[:2, 2] = anchor - linear @ anchor
    fixed = cv2.warpPerspective(mask, expected, (128, 128), flags=cv2.INTER_NEAREST)
    def modality(value):
        return SimpleNamespace(tool_mask=value, tip=SimpleNamespace(point=anchor),
                               ray=SimpleNamespace(direction=np.array([0., -1.])))
    fit = TipAxisTverskyRegistrar(
        tversky_alpha=.5, tversky_beta=.5, scale_search_bounds=(.9, 1.5),
        scale_grid_size=50, rotation_range_deg=5, rotation_grid_size=11,
    ).fit(modality(fixed), modality(mask))
    assert abs(fit.scale - 1.2) < .025
    assert abs(fit.rotation_offset_deg - 4) <= 1
    assert fit.score > .97
    np.testing.assert_allclose((fit.homography @ np.r_[anchor, 1])[:2], anchor, atol=1e-10)




def test_top_exit_wins_over_leftward_ray_that_actually_hits_bottom():
    from fido_pipeline.keypoint_registration.forceps.geometry import boundary_tip_direction

    center = np.array([32., 32.])
    axis = np.array([.2, -1.])
    axis /= np.linalg.norm(axis)
    for sign in (1, -1):
        direction, edge = boundary_tip_direction(center, sign * axis, (64, 64))
        assert edge == "top"
        assert direction[0] > 0  # Correct tip is rightward/upward, not leftward.
        np.testing.assert_allclose(direction, axis)


def test_oct_projected_tip_follows_top_exit_end_to_end():
    from fido_pipeline.keypoint_registration.forceps.geometry import modality_geometry

    mask = np.zeros((64, 64), bool)
    for y in range(10, 55):
        x = int(round(38 - .2 * y))
        mask[y, x-2:x+3] = True
    result = modality_geometry(cached_modality(mask, keypoints(junction=False), oct_modality=True),
                               "oct", "mask_extreme", MaskPCAAxisEstimator())
    assert result.tip.success
    assert result.ray.direction[0] > 0
    assert result.ray.direction[1] < 0
    assert result.tip.point[1] < 12
    assert result.diagnostics["tip_boundary_edge"] == "top"
    np.testing.assert_allclose(result.diagnostics["tip_boundary_point"][1], 0, atol=1e-10)


def test_oct_model_receives_training_channels_for_forceps_and_cannula():
    import torch
    from types import SimpleNamespace
    from fido_pipeline.keypoint_registration.keypoints import MaskKeypointExtractor
    from fido_pipeline.keypoint_registration.pipeline import ToolKeypointRegistrationPipeline

    masks = {name: np.zeros((16, 32), bool) for name in ('forceps', 'cannula')}
    masks['forceps'][2:6, 3:9] = True
    masks['cannula'][9:14, 20:25] = True
    received = []
    def model(tensor):
        received.append(tensor.cpu().numpy()[0])
        return torch.zeros((1, 2, 16, 32)), torch.zeros((1, 2))
    segmenter = SimpleNamespace(
        segment=lambda _: None,
        tool_mask=lambda _, name: masks[name],
        tool_probability=lambda _, name: masks[name].astype(np.float32),
    )
    extractor = MaskKeypointExtractor(model, torch.device('cpu'), ('tip', 'junction'))
    for tool in ('forceps', 'cannula'):
        pipeline = SimpleNamespace(tool_name=tool, oct_segmenter=segmenter,
                                   oct_keypoint_extractor=extractor, oct_resample_shape=(32, 32))
        ToolKeypointRegistrationPipeline._precompute_oct(pipeline, SimpleNamespace(oct_volume=None))
        np.testing.assert_array_equal(received[-1], np.stack([
            masks['forceps'], masks['cannula'], masks['forceps'] | masks['cannula'],
        ]))


def test_top_has_priority_even_when_left_is_nearer():
    from fido_pipeline.keypoint_registration.forceps.geometry import boundary_tip_direction

    axis = np.array([1., -1.]) / np.sqrt(2)
    for sign in (1, -1):
        direction, edge = boundary_tip_direction(np.array([5., 40.]), sign * axis, (64, 64))
        assert edge == "top"
        np.testing.assert_allclose(direction, axis)
    direction, edge = boundary_tip_direction(np.array([5., 40.]), np.array([1., 1.])/np.sqrt(2), (64, 64))
    assert edge == "left"  # The other ray hits bottom, not top.
    assert direction[0] < 0






def test_bilateral_correspondence_priority_and_exact_pinning():
    from types import SimpleNamespace
    from fido_pipeline.keypoint_registration.forceps import BilateralForcepsRegistrationPipeline
    from fido_pipeline.keypoint_registration.pipeline import PrecomputedCase
    from fido_pipeline.keypoint_registration.registration import TipAxisTverskyRegistrar

    mask = np.zeros((64,64), bool)
    mask[5:55,28:34] = True
    pipeline = BilateralForcepsRegistrationPipeline(SimpleNamespace(
        cf_ray_estimator=MaskPCAAxisEstimator(), oct_ray_estimator=MaskPCAAxisEstimator(),
        registrar=TipAxisTverskyRegistrar(scale_search_bounds=(.8,1.2), scale_grid_size=15),
        evaluator=None, fallback_homography=np.eye(3),
    ))
    for cf_j, oct_j, cf_n, oct_n, strategy in (
        (True,True,2,2,"tip_mean"), (True,True,0,0,"mask_extreme"),
        (True,True,2,1,"mask_extreme"), (True,True,1,2,"mask_extreme"),
        (True,False,2,2,"tip_mean"), (False,False,2,2,"tip_mean"),
        (True,False,2,1,"mask_extreme"), (False,True,1,2,"mask_extreme"),
        (False,False,0,0,"mask_extreme"),
    ):
        cf_kp, oct_kp = keypoints(junction=cf_j,tips=cf_n), keypoints(junction=oct_j,tips=oct_n)
        pre = PrecomputedCase("test",cached_modality(mask,cf_kp),
                              cached_modality(mask,oct_kp,oct_modality=True),None)
        result = pipeline.finish(pre)
        assert result.success
        assert pipeline.last_anchor_strategy == strategy
        assert result.cf.tip.source_channel == result.oct.tip.source_channel == strategy
        assert result.cf.keypoints is cf_kp and result.oct.keypoints is oct_kp
        for value in (result.cf,result.oct):
            assert not any(name.startswith("refinement") for name in value.diagnostics)
            assert len(value.ray.path) == len(MaskPCAAxisEstimator().estimate(mask).path)
        if strategy == "tip_mean":
            np.testing.assert_allclose(result.cf.tip.point, (30,10))
            np.testing.assert_allclose(result.oct.tip.point, (33,10))
        else:
            for value in (result.cf,result.oct):
                assert mask[tuple(value.tip.point.astype(int)[::-1])]
        np.testing.assert_allclose((result.fit.homography @ np.r_[result.oct.tip.point,1])[:2],
                                   result.cf.tip.point,atol=1e-10)
        assert result.fit.rotation_offset_deg == result.fit.anchor_shift_px == 0
        mapped_axis = result.fit.homography[:2, :2] @ result.oct.ray.direction
        mapped_axis /= np.linalg.norm(mapped_axis)
        np.testing.assert_allclose(mapped_axis, result.cf.ray.direction, atol=1e-10)

        comparison = pipeline.compare_anchors(pre)
        assert list(comparison) == (["tip_mean", "mask_extreme", "mask_side_mean"] if cf_n == oct_n == 2
                                    else ["mask_extreme", "mask_side_mean"])
        for name, candidate in comparison.items():
            assert candidate.success
            assert candidate.cf.tip.source_channel == candidate.oct.tip.source_channel == name
            assert candidate.cf.keypoints is cf_kp and candidate.oct.keypoints is oct_kp
            np.testing.assert_allclose(candidate.cf.ray.direction, result.cf.ray.direction)
            np.testing.assert_allclose(candidate.oct.ray.direction, result.oct.ray.direction)
            np.testing.assert_allclose(
                (candidate.fit.homography @ np.r_[candidate.oct.tip.point, 1])[:2],
                candidate.cf.tip.point, atol=1e-10,
            )
        for value in (comparison["mask_extreme"].cf, comparison["mask_extreme"].oct):
            assert mask[tuple(value.tip.point.astype(int)[::-1])]
        if cf_n != 2 or oct_n != 2:
            import pytest
            with pytest.raises(ValueError, match="exactly two"):
                pipeline.finish(pre, strategy="tip_mean")


def _wedge_mask(*, apex_x=38, base_left=15, base_right=45, top=10, bottom=59, shape=(64, 64)):
    """A tapering wedge (wide base, single-pixel apex) whose apex is
    deliberately OFF the base's own centerline (base center=30, apex=38) --
    exactly the asymmetric-tip shape that leans ``extreme_tip``'s single
    farthest-along-axis pixel toward one side."""
    mask = np.zeros(shape, bool)
    for y in range(top, bottom + 1):
        t = (y - top) / (bottom - top)
        left = apex_x + t * (base_left - apex_x)
        right = apex_x + t * (base_right - apex_x)
        mask[y, int(round(left)):int(round(right)) + 1] = True
    return mask


def test_bilateral_extreme_tip_centers_between_left_and_right_sides():
    from fido_pipeline.keypoint_registration.forceps.geometry import bilateral_extreme_tip, extreme_tip

    mask = _wedge_mask()
    ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys)).astype(float)
    center = points.mean(axis=0)
    direction = np.array([0.0, -1.0])  # "up" is the tip direction
    base_center_x = 30.0  # (15 + 45) / 2

    single, _ = extreme_tip(points, center, direction)
    anchor, sides = bilateral_extreme_tip(points, center, direction)

    assert len(sides) == 2
    np.testing.assert_allclose(single, (38, 10))  # the single apex pixel, off the base centerline
    # The bilateral mean of the two side-most tips pulls back toward the
    # base's own centerline, compared to the single (off-center) apex pixel.
    assert abs(anchor[0] - base_center_x) < abs(single[0] - base_center_x)
    np.testing.assert_allclose(anchor, np.mean(sides, axis=0))


def test_bilateral_extreme_tip_falls_back_when_mask_is_one_sided():
    from fido_pipeline.keypoint_registration.forceps.geometry import bilateral_extreme_tip

    # A perfectly vertical, 1px-wide mask: every pixel has lateral offset 0,
    # so the "<= 0" bucket takes everything and the ">" bucket is empty.
    mask = np.zeros((64, 64), bool)
    mask[10:50, 30] = True
    ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys)).astype(float)
    center = points.mean(axis=0)
    direction = np.array([0.0, -1.0])

    anchor, sides = bilateral_extreme_tip(points, center, direction)
    assert len(sides) == 1
    np.testing.assert_allclose(anchor, (30, 10))


def test_mask_side_mean_strategy_is_accepted_and_centers_an_asymmetric_tip():
    from fido_pipeline.keypoint_registration.forceps.geometry import modality_geometry

    # A symmetric base (keeps the whole-mask PCA axis vertical) with a thin
    # spike sticking up off to one side -- the spike alone is the single
    # farthest-along-axis point, exactly the "leans to a side" failure mode.
    mask = np.zeros((64, 64), bool)
    mask[20:60, 20:40] = True   # base, horizontal centerline at x=30
    mask[10:20, 36:38] = True   # off-center spike toward the tip direction
    base_center_x = 30.0

    result_extreme = modality_geometry(
        cached_modality(mask, keypoints(junction=False, tips=0)), "cf", "mask_extreme", MaskPCAAxisEstimator(),
    )
    result_side_mean = modality_geometry(
        cached_modality(mask, keypoints(junction=False, tips=0)), "cf", "mask_side_mean", MaskPCAAxisEstimator(),
    )
    assert result_side_mean.tip.success
    assert result_side_mean.tip.source_channel == "mask_side_mean"
    assert len(result_side_mean.diagnostics["mask_side_points"]) == 2
    # mask_side_mean pulls back toward the base centerline compared to the
    # single (off-center, spike-only) mask_extreme point.
    assert abs(result_side_mean.tip.point[0] - base_center_x) < abs(result_extreme.tip.point[0] - base_center_x)


def test_mask_tip_fallback_for_missing_predictions_and_bottom_right_exits():
    from fido_pipeline.keypoint_registration.forceps.geometry import modality_geometry

    mask = np.zeros((64,64),bool)
    for x in range(54,63): mask[116-x,x] = True
    result = modality_geometry(cached_modality(mask,keypoints(junction=False,tips=0),oct_modality=True),
                               "oct","mask_extreme",MaskPCAAxisEstimator())
    assert result.tip.success
    assert result.diagnostics["axis_direction_source"] == "upward_when_no_top_left_exit"
    assert mask[tuple(result.tip.point.astype(int)[::-1])]
    empty = modality_geometry(cached_modality(np.zeros_like(mask),keypoints()),
                              "cf","mask_extreme",MaskPCAAxisEstimator())
    assert not empty.tip.success
    assert empty.tip.reason == "empty_mask"
