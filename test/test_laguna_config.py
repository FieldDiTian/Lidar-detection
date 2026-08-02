import ast
import importlib.util
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest
import yaml


CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "laguna_segmentation.yaml"
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = REPOSITORY_ROOT / "scripts" / "audit_laguna_assumptions.py"
LAUNCH_PATH = REPOSITORY_ROOT / "launch" / "laguna_segmentation.launch.py"


def _load_audit_module():
    specification = importlib.util.spec_from_file_location(
        "laguna_assumption_audit", AUDIT_PATH
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    return module


def _literal_assignment(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for statement in tree.body:
        if not isinstance(statement, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id == name
            for target in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise AssertionError(f"{name} was not found in {path}")


def _launch_lidar_transforms():
    tree = ast.parse(
        LAUNCH_PATH.read_text(encoding="utf-8"),
        filename=str(LAUNCH_PATH),
    )
    transforms = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "_static_lidar_transform":
            continue
        assert len(node.args) == 4
        child = ast.literal_eval(node.args[1])
        xyz = ast.literal_eval(node.args[2])
        yaw = ast.literal_eval(node.args[3])
        transforms[child] = (xyz, (0.0, 0.0, yaw))
    return transforms


@pytest.fixture(scope="module")
def parameters():
    document = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return document["laguna_segmentation"]["ros__parameters"]


def test_laguna_topics_and_output_contract(parameters):
    sensors = parameters["sensors"]
    assert sensors["front"]["topic"] == "/luminar_front/points"
    assert sensors["left"]["topic"] == "/luminar_left/points"
    assert sensors["right"]["topic"] == "/luminar_right/points"
    assert {sensors[name]["sensor_id"] for name in ("front", "left", "right")} == {
        0,
        1,
        2,
    }
    assert parameters["output_frame"] == "base_link"

    outputs = parameters["outputs"]
    assert outputs == {
        "segmented_points_topic": "/lidar_detection/segmented_points",
        "non_ground_points_topic": "/lidar_detection/non_ground_points",
        "clustered_non_ground_points_topic": (
            "/lidar_detection/clustered_non_ground_points"
        ),
        "cluster_markers_topic": "/lidar_detection/cluster_markers",
        "diagnostics_topic": "/lidar_detection/segmentation_diagnostics",
        "latency_topic": "/lidar_detection/segmentation_latency_ms",
    }


def test_race_common_av24_extrinsics(parameters):
    sensors = parameters["sensors"]
    expected = {
        "front": [2.222, 0.005, 0.448, 0.0, 0.0, 0.0],
        "left": [1.564, 0.149, 0.535, 0.0, 0.0, math.radians(112.5)],
        "right": [1.574, -0.153, 0.535, 0.0, 0.0, math.radians(-112.5)],
    }
    for name, xyz_rpy in expected.items():
        assert sensors[name]["extrinsic_xyz_rpy"] == pytest.approx(
            xyz_rpy, abs=1.0e-12
        )


def test_launch_yaml_and_audit_extrinsics_are_consistent(parameters):
    launch_transforms = _launch_lidar_transforms()
    audit_transforms = _literal_assignment(
        AUDIT_PATH, "EXPECTED_TRANSFORMS"
    )
    sensor_names = ("front", "left", "right")
    assert set(launch_transforms) == {
        f"luminar_{name}" for name in sensor_names
    }
    assert set(audit_transforms) == {
        f"luminar_{name}_joint" for name in sensor_names
    }

    for name in sensor_names:
        sensor = parameters["sensors"][name]
        yaml_transform = sensor["extrinsic_xyz_rpy"]
        launch_xyz, launch_rpy = launch_transforms[sensor["frame_id"]]
        audit_xyz, audit_rpy = audit_transforms[
            f"{sensor['frame_id']}_joint"
        ]
        assert launch_xyz == pytest.approx(
            yaml_transform[:3], abs=1.0e-12
        )
        assert launch_rpy == pytest.approx(
            yaml_transform[3:], abs=1.0e-12
        )
        assert audit_xyz == pytest.approx(
            yaml_transform[:3], abs=1.0e-12
        )
        assert audit_rpy == pytest.approx(
            yaml_transform[3:], abs=1.0e-12
        )

    launch_tree = ast.parse(
        LAUNCH_PATH.read_text(encoding="utf-8"),
        filename=str(LAUNCH_PATH),
    )
    helper = next(
        node
        for node in launch_tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_static_lidar_transform"
    )
    string_literals = {
        node.value
        for node in ast.walk(helper)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
    }
    assert "--frame-id" in string_literals
    assert "base_link" in string_literals
    assert parameters["output_frame"] == "base_link"


def test_laguna_range_image_and_paper_parameters(parameters):
    assert parameters["input_adapter"] == {
        "minimum_existence_probability_uint8": 128
    }

    segmentation = parameters["segmentation"]
    assert segmentation["max_rows"] >= 64
    assert segmentation["columns"] == 1100
    assert segmentation["min_azimuth_rad"] == pytest.approx(-1.11)
    assert segmentation["max_azimuth_rad"] == pytest.approx(1.11)
    assert segmentation["wrap_azimuth"] is False
    assert segmentation["collect_debug_images"] is False

    assert segmentation["savitzky_golay_window"] == 5
    assert segmentation["ground_slope_threshold_rad"] == pytest.approx(
        math.radians(20.0)
    )
    # Dataset/sensor observability adapter; this is deliberately separate from
    # the paper's 20-degree semantic threshold.
    assert segmentation["minimum_ground_pair_distance_m"] == pytest.approx(
        0.005
    )
    assert segmentation["segment_beta_threshold_rad"] == pytest.approx(
        math.radians(2.5)
    )
    assert segmentation["ngrir_window"] == 9
    assert segmentation["ngrir_max_range_difference_m"] == pytest.approx(5.0)
    assert segmentation["ngrir_observed_recovery"] == {
        "enabled": True,
        "max_range_delta_m": pytest.approx(5.0),
        "max_same_label_3d_distance_m": pytest.approx(1.0),
    }

    merge = parameters["merge"]
    assert merge["maximum_point_distance_m"] == pytest.approx(1.8)
    assert merge["vertical_ground_cleanup"] == {
        "enabled": True,
        "minimum_vertical_span_m": pytest.approx(0.03),
    }
    assert merge["front_left"] == {
        "enabled": True,
        "front_side": "maximum",
        "left_side": "minimum",
    }
    assert merge["front_right"] == {
        "enabled": True,
        "front_side": "minimum",
        "right_side": "maximum",
    }
    assert merge["rear"] == {
        "enabled": True,
        "left_side": "maximum",
        "right_side": "minimum",
    }


def test_one_millisecond_nearest_stamp_synchronization(parameters):
    synchronization = parameters["synchronization"]
    assert synchronization["tolerance_ms"] == pytest.approx(1.0)
    assert synchronization["queue_size"] > 0
    assert synchronization["qos_depth"] >= 10
    assert synchronization["processing_queue_size"] >= 10
    assert synchronization["input_reliability"] == "reliable"
    assert synchronization["strict_input_frame_id"] is True

    qos_path = REPOSITORY_ROOT / "config" / "laguna_replay_reliable_qos.yaml"
    qos = yaml.safe_load(qos_path.read_text(encoding="utf-8"))
    lidar_topics = {
        "/luminar_front/points",
        "/luminar_left/points",
        "/luminar_right/points",
    }
    # The backend replay contract is the three reliable LiDAR inputs.  A
    # transient-local /tf_static override may be present for late-joining GUI
    # clients, but it is deliberately optional for a backend-only checkout.
    assert lidar_topics <= set(qos)
    assert set(qos) <= lidar_topics | {"/tf_static"}
    for topic in lidar_topics:
        profile = qos[topic]
        assert profile["reliability"] == "reliable"
        assert profile["durability"] == "volatile"
        assert profile["depth"] >= synchronization["qos_depth"]
    if "/tf_static" in qos:
        assert qos["/tf_static"] == {
            "reliability": "reliable",
            "durability": "transient_local",
            "history": "keep_last",
            "depth": 100,
        }

    visualization = parameters["visualization"]
    assert visualization["enabled"] is True
    assert visualization["marker_minimum_points"] > 0
    assert visualization["publish_every_n_sets"] == 5


def test_laguna_motion_compensation_contract(parameters):
    motion = parameters["motion_compensation"]
    assert motion["enabled"] is True
    assert motion["ego_odometry_topic"] == "/localization/global/odom"
    assert motion["map_frame"] == "map"
    assert motion["ego_child_frame"] == "cg"
    assert motion["ego_rear_to_cg_x_m"] == pytest.approx(1.248)
    assert motion["odom_maximum_side_gap_s"] == pytest.approx(0.020)
    assert motion["bucket_width_s"] == pytest.approx(0.005)
    assert motion["reference_time"] == "scan_end"
    assert motion["odom_buffer_s"] >= 5.0
    assert motion["odom_wait_timeout_s"] == pytest.approx(0.100)


def test_reuses_perception_ws_decoder_contract_without_duplicate_decoder(parameters):
    assert "decoder" not in parameters
    assert not (
        REPOSITORY_ROOT
        / "include"
        / "lidar_detection"
        / "pointcloud2_decoder.hpp"
    ).exists()
    assert not (REPOSITORY_ROOT / "src" / "pointcloud2_decoder.cpp").exists()

    cmake = (REPOSITORY_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "PERCEPTION_WS_ROOT" in cmake
    assert "src/perception_ws_luminar_adapter.cpp" in cmake
    assert "src/pointcloud2_decoder.cpp" not in cmake


def test_installed_script_runtime_dependencies_are_declared():
    package = ET.parse(REPOSITORY_ROOT / "package.xml").getroot()
    declared = {
        element.text
        for tag in ("depend", "exec_depend")
        for element in package.findall(tag)
        if element.text is not None
    }
    assert {
        "nav_msgs",
        "python3-numpy",
        "python3-scipy",
        "python3-yaml",
        "race_msgs",
        "rclpy",
        "rosbag2_py",
        "rosbag2_storage_mcap",
        "rosidl_runtime_py",
        "sensor_msgs_py",
    } <= declared


def test_map_audit_is_reported_but_does_not_gate_stage_a(tmp_path):
    audit = _load_audit_module()
    missing_map = audit.audit_map(tmp_path / "missing_map.pcd")
    assert missing_map["failures"] == ["map file is missing"]
    assert missing_map["stage_scope"] == "Stage B and later"
    assert missing_map["affects_stage_a_verdict"] is False

    report = {
        "perception_ws": {"failures": []},
        "urdf": {"failures": []},
        "bag": {"failures": []},
        "map": missing_map,
    }
    result = audit.apply_stage_gates(report)

    assert result["passed"] is True
    assert result["stage_a_passed"] is True
    assert result["verdict"] == "PASS"
    assert result["stage_gates"]["stage_a"]["passed"] is True
    assert result["stage_gates"]["stage_b_and_later"]["passed"] is False
    assert result["stage_gates"]["stage_b_and_later"]["verdict"] == "FAIL"


def test_stage_a_audit_failure_still_fails_top_level_verdict():
    audit = _load_audit_module()
    report = {
        "perception_ws": {"failures": ["decoder contract changed"]},
        "urdf": {"failures": []},
        "bag": {"failures": []},
        "map": {"failures": []},
    }

    result = audit.apply_stage_gates(report)

    assert result["passed"] is False
    assert result["stage_a_passed"] is False
    assert result["verdict"] == "FAIL"
    assert result["stage_gates"]["stage_a"]["failures_by_audit"] == {
        "perception_ws": ["decoder contract changed"]
    }
    assert result["stage_gates"]["stage_b_and_later"]["passed"] is True


def test_assumption_audit_accepts_an_explicit_per_dataset_decode_config(
    tmp_path, monkeypatch
):
    audit = _load_audit_module()
    repository = tmp_path / "perception-ws"
    decoder = (
        repository
        / "src/pcap/src/decoders/luminar_iris_decoder.cpp"
    )
    codec = (
        repository
        / "src/pcap/thirdparty/luminar_sdk/lib/"
        "lum_drivers_lidar_iris_codecs/include/"
        "lum_drivers_lidar_iris_codecs/combined_layer_codec.h"
    )
    decoder.parent.mkdir(parents=True)
    codec.parent.mkdir(parents=True)
    decoder.write_text(
        "\n".join(
            (
                "field.datatype = sensor_msgs::msg::PointField::FLOAT64",
                "const double rel_sec = 0.0;",
                "UnstructuredCombinedLayer",
            )
        )
    )
    codec.write_text("// sdk codec\n")
    dataset_config = tmp_path / "run2_decode.yaml"
    dataset_config.write_text("sensor_groups: []\n")
    monkeypatch.setattr(audit, "EXPECTED_DECODER_SHA256", audit._sha256(decoder))
    monkeypatch.setattr(audit, "git_state", lambda _: {"head": "test"})

    report = audit.audit_perception_ws(repository, dataset_config)

    assert report["failures"] == []
    assert report["decode_config_path"] == str(dataset_config.resolve())
    assert report["decode_config_sha256"] == audit._sha256(dataset_config)


def test_assumption_audit_cli_preserves_explicit_decode_config():
    audit = _load_audit_module()
    arguments = audit.parse_arguments(
        [
            "--bag",
            "/tmp/decoded",
            "--decode-config",
            "/tmp/run2_decode.yaml",
        ]
    )

    assert arguments.bag == Path("/tmp/decoded")
    assert arguments.decode_config == Path("/tmp/run2_decode.yaml")
