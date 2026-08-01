import numpy as np
import pytest

from piece_vision.geometric_solver.contacts import (
    AlignmentMode,
    ContactKind,
    build_edge_contacts,
)
from piece_vision.geometric_solver.edges import PuzzleEdge
from piece_vision.geometric_solver.transforms import (
    align_reversed_intervals,
    apply_rigid,
)
def make_edge(piece_index, edge_index, start, end):
    start_array = np.asarray(start, dtype=np.float64)
    end_array = np.asarray(end, dtype=np.float64)
    return PuzzleEdge(
        piece_index=piece_index,
        edge_index=edge_index,
        start_mm=start_array,
        end_mm=end_array,
        length_mm=float(np.linalg.norm(end_array - start_array)),
    )


def test_short_edge_generates_start_midpoint_and_end_relations():
    target = make_edge(0, 0, (0.0, 0.0), (100.0, 0.0))
    source = make_edge(1, 0, (0.0, 0.0), (30.0, 0.0))

    contacts = build_edge_contacts(
        [target],
        [source],
        vision_uncertainty_mm=2.5,
    )

    assert [
        (contact.mode, contact.target_interval, contact.source_interval)
        for contact in contacts
    ] == [
        (AlignmentMode.START, (0.0, 0.3), (0.0, 1.0)),
        (AlignmentMode.MIDPOINT, (0.35, 0.65), (0.0, 1.0)),
        (AlignmentMode.END, (0.7, 1.0), (0.0, 1.0)),
    ]
    assert all(
        contact.kind is ContactKind.PARTIAL for contact in contacts
    )
    assert all(
        contact.overlap_ratio == pytest.approx(0.3)
        for contact in contacts
    )


def test_long_source_records_partial_intervals_on_source_edge():
    target = make_edge(0, 2, (0.0, 0.0), (30.0, 0.0))
    source = make_edge(1, 3, (0.0, 0.0), (100.0, 0.0))

    contacts = build_edge_contacts(
        [target],
        [source],
        vision_uncertainty_mm=2.5,
    )

    assert [contact.target_interval for contact in contacts] == [
        (0.0, 1.0),
        (0.0, 1.0),
        (0.0, 1.0),
    ]
    assert [contact.source_interval for contact in contacts] == [
        (0.0, 0.3),
        (0.35, 0.65),
        (0.7, 1.0),
    ]


def test_complete_edge_yields_one_complete_relation():
    target = make_edge(0, 0, (0.0, 0.0), (100.0, 0.0))
    source = make_edge(1, 0, (0.0, 0.0), (98.0, 0.0))

    contacts = build_edge_contacts(
        [target],
        [source],
        vision_uncertainty_mm=2.5,
    )

    assert len(contacts) == 1
    assert contacts[0].kind is ContactKind.COMPLETE
    assert contacts[0].mode is AlignmentMode.COMPLETE
    assert contacts[0].target_interval == (0.0, 1.0)
    assert contacts[0].source_interval == (0.0, 1.0)
    assert contacts[0].normalized_length_error == pytest.approx(0.02)


def test_low_edge_ratio_is_kept_as_three_partial_contacts():
    target = make_edge(0, 0, (0.0, 0.0), (100.0, 0.0))
    source = make_edge(1, 0, (0.0, 0.0), (21.0, 0.0))

    contacts = build_edge_contacts(
        [target],
        [source],
        vision_uncertainty_mm=2.5,
    )

    assert [contact.mode for contact in contacts] == [
        AlignmentMode.START,
        AlignmentMode.MIDPOINT,
        AlignmentMode.END,
    ]
    assert all(contact.kind is ContactKind.PARTIAL for contact in contacts)
    assert all(contact.overlap_ratio == pytest.approx(0.21) for contact in contacts)


def test_near_equal_edges_outside_uncertainty_keep_all_partial_alignments():
    target = make_edge(0, 0, (0.0, 0.0), (100.0, 0.0))
    source = make_edge(1, 0, (0.0, 0.0), (92.0, 0.0))

    contacts = build_edge_contacts(
        [target],
        [source],
        vision_uncertainty_mm=2.5,
    )

    assert [contact.mode for contact in contacts] == [
        AlignmentMode.START,
        AlignmentMode.MIDPOINT,
        AlignmentMode.END,
    ]
    assert all(
        contact.kind is ContactKind.PARTIAL for contact in contacts
    )


def test_interval_alignment_is_rigid_and_reverses_edge_direction():
    target = make_edge(0, 0, (10.0, 20.0), (110.0, 20.0))
    source = make_edge(1, 0, (4.0, 8.0), (34.0, 8.0))

    rotation, translation, residual = align_reversed_intervals(
        source,
        (0.0, 1.0),
        target,
        (0.0, 0.3),
    )
    transformed = apply_rigid(
        np.vstack((source.start_mm, source.end_mm)),
        rotation,
        translation,
    )

    assert transformed == pytest.approx(
        np.array([[40.0, 20.0], [10.0, 20.0]])
    )
    assert rotation.T @ rotation == pytest.approx(np.eye(2), abs=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    assert residual == pytest.approx(0.0, abs=1e-9)


def test_contact_order_is_stable_and_inputs_are_not_modified():
    target_edges = [
        make_edge(0, 1, (0.0, 0.0), (80.0, 0.0)),
        make_edge(0, 0, (0.0, 0.0), (100.0, 0.0)),
    ]
    source_edges = [
        make_edge(1, 1, (0.0, 0.0), (78.0, 0.0)),
        make_edge(1, 0, (0.0, 0.0), (30.0, 0.0)),
    ]
    target_before = [
        (edge.start_mm.copy(), edge.end_mm.copy()) for edge in target_edges
    ]

    first = build_edge_contacts(
        target_edges,
        source_edges,
        vision_uncertainty_mm=2.5,
    )
    second = build_edge_contacts(
        target_edges,
        source_edges,
        vision_uncertainty_mm=2.5,
    )

    assert first == second
    assert first[0].kind is ContactKind.COMPLETE
    partial_errors = [
        contact.normalized_length_error
        for contact in first
        if contact.kind is ContactKind.PARTIAL
    ]
    assert partial_errors == sorted(partial_errors)
    for edge, (start, end) in zip(target_edges, target_before):
        assert np.array_equal(edge.start_mm, start)
        assert np.array_equal(edge.end_mm, end)


@pytest.mark.parametrize("uncertainty", [0.0, -1.0, np.nan, np.inf])
def test_contact_builder_rejects_invalid_vision_uncertainty(uncertainty):
    target = make_edge(0, 0, (0.0, 0.0), (100.0, 0.0))
    source = make_edge(1, 0, (0.0, 0.0), (60.0, 0.0))

    with pytest.raises(ValueError, match="vision_uncertainty_mm"):
        build_edge_contacts(
            [target],
            [source],
            vision_uncertainty_mm=uncertainty,
        )
