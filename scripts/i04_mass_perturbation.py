"""Scale the mass and inertia of the Panda hand, keeping the other links fixed."""

import math

HAND_BODY = "panda_hand"


def read_mass_properties(robot):
    view = robot.root_physx_view
    return view.get_masses().clone(), view.get_inertias().clone()


def scale_hand_mass(robot, hand_index, scale):
    import torch

    masses, inertias = read_mass_properties(robot)
    scaled_masses, scaled_inertias = masses.clone(), inertias.clone()
    scaled_masses[:, hand_index] *= scale
    scaled_inertias[:, hand_index] *= scale
    indices = torch.arange(masses.shape[0], dtype=torch.long, device="cpu")
    view = robot.root_physx_view
    view.set_masses(scaled_masses, indices)
    view.set_inertias(scaled_inertias, indices)
    return masses, inertias


def verify_hand_mass(robot, hand_index, scale, original):
    import torch

    masses, inertias = read_mass_properties(robot)
    expected_masses, expected_inertias = (values.clone() for values in original)
    expected_masses[:, hand_index] *= scale
    expected_inertias[:, hand_index] *= scale
    if not (
        torch.allclose(masses, expected_masses, rtol=1e-6, atol=1e-8)
        and torch.allclose(inertias, expected_inertias, rtol=1e-6, atol=1e-8)
    ):
        raise RuntimeError("PhysX mass or inertia differs from the fixed hand perturbation.")
    record = {
        "body": HAND_BODY, "nominal_mass_kg": float(original[0][0, hand_index]),
        "actual_mass_kg": float(masses[0, hand_index]),
        "nominal_inertia_kg_m2": original[1][0, hand_index].tolist(),
        "actual_inertia_kg_m2": inertias[0, hand_index].tolist(),
    }
    check_hand_mass_record(record, scale)
    return record


def check_hand_mass_record(record, scale):
    nominal = record["nominal_mass_kg"]
    actual = record["actual_mass_kg"]
    before, after = record["nominal_inertia_kg_m2"], record["actual_inertia_kg_m2"]
    if (
        record["body"] != HAND_BODY
        or not math.isfinite(nominal) or nominal <= 0
        or not math.isclose(actual, nominal * scale, rel_tol=1e-6, abs_tol=1e-8)
        or len(before) != 9 or len(after) != 9
        or any(not math.isfinite(a) or not math.isclose(b, a * scale, rel_tol=1e-6, abs_tol=1e-8)
               for a, b in zip(before, after, strict=True))
    ):
        raise ValueError("The recorded panda_hand mass or inertia does not match the requested scale.")
