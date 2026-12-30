"""Test functions and CLI of ``extract_renewal_events.py``."""


# Standard libraries
import pathlib
import subprocess
import sys

# Third-party libraries
import extract_renewal_events as ere
import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.coordinates.memory import MemoryReader
from scipy import sparse

# First-party libraries
import mdtools as mdt


SCRIPT_PATH = (
    pathlib.Path(__file__).resolve().parent / "extract_renewal_events.py"
)


def _make_universe(coords, box=(50.0, 50.0, 50.0, 90.0, 90.0, 90.0)):
    """Create a minimal in-memory MDAnalysis Universe."""
    coords = np.asarray(coords, dtype=np.float32)
    n_frames, n_atoms, _ = coords.shape
    u = mda.Universe.empty(
        n_atoms=n_atoms,
        n_residues=n_atoms,
        atom_resindex=np.arange(n_atoms),
        trajectory=True,
    )
    u.add_TopologyAttr("name", [f"A{i}" for i in range(n_atoms)])
    u.add_TopologyAttr(
        "resname",
        ["REF" if i < 2 else "SEL" for i in range(n_atoms)],
    )
    u.add_TopologyAttr("masses", np.ones(n_atoms, dtype=np.float64))
    dimensions = np.tile(np.asarray(box, dtype=np.float32), (n_frames, 1))
    u.load_new(coords, format=MemoryReader, dimensions=dimensions, dt=1.0)
    return u


def _write_trajectory_files(tmp_path, coords):
    """Write a synthetic PDB topology and DCD trajectory to disk."""
    u = _make_universe(coords)
    top_file = tmp_path / "top.pdb"
    trj_file = tmp_path / "trj.dcd"
    u.trajectory[0]
    u.atoms.write(str(top_file))
    with mda.Writer(str(trj_file), n_atoms=u.atoms.n_atoms) as writer:
        for _ in u.trajectory:
            writer.write(u.atoms)
    return top_file, trj_file


@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize("coord_traj", [False, True])
def test_empty_first_frame_renewal_events(verbose, coord_traj):
    """
    Verify that an empty initial contact matrix does not cause an
    IndexError and yields the exact trackable renewal events.
    """
    n_frames = 6
    coords = np.zeros((n_frames, 3, 3), dtype=np.float32)
    for t in range(n_frames):
        coords[t, 0] = [float(t), 0.0, 0.0]
        coords[t, 1] = [0.0, float(2 * t), 0.0]
        coords[t, 2] = [0.0, 0.0, float(3 * t)]
    u = _make_universe(coords)
    ref = u.select_atoms("resname REF")
    sel = u.select_atoms("resname SEL")

    # Frame 0 has zero contacts; ref 0 binds sel 0 at frames 1..2;
    # ref 1 binds sel 0 at frames 2..4.
    cms = [
        sparse.csr_matrix((2, 1), dtype=bool),
        sparse.csr_matrix([[True], [False]], dtype=bool),
        sparse.csr_matrix([[True], [True]], dtype=bool),
        sparse.csr_matrix([[False], [True]], dtype=bool),
        sparse.csr_matrix([[False], [True]], dtype=bool),
        sparse.csr_matrix((2, 1), dtype=bool),
    ]

    result = ere.extract_renewal_events(
        universe=u,
        ref=ref,
        sel=sel,
        cms=cms,
        coord_traj=coord_traj,
        verbose=verbose,
    )
    if coord_traj:
        assert len(result) == 9
        *events, traj = result
    else:
        assert len(result) == 8
        events = result

    (
        refix_t0,
        selix_t0,
        t0,
        trenew,
        refpos_t0,
        selpos_t0,
        refdispl,
        seldispl,
    ) = events

    assert np.array_equal(refix_t0, np.array([0, 1], dtype=np.uint32))
    assert np.array_equal(selix_t0, np.array([0, 0], dtype=np.uint32))
    assert np.array_equal(t0, np.array([1, 2], dtype=np.uint32))
    assert np.array_equal(trenew, np.array([2, 3], dtype=np.uint32))
    assert np.allclose(refpos_t0, [[1.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    assert selpos_t0.dtype == np.float32
    assert np.allclose(selpos_t0, [[0.0, 0.0, 3.0], [0.0, 0.0, 6.0]])
    assert np.allclose(refdispl, [[2.0, 0.0, 0.0], [0.0, 6.0, 0.0]])
    assert np.allclose(seldispl, [[0.0, 0.0, 6.0], [0.0, 0.0, 9.0]])
    assert np.column_stack(events).shape == (2, 16)

    if coord_traj:
        expected_traj = np.array(
            [[-1, 0, 0, -1, -1, -1], [-1, -1, 0, 0, 0, -1]], dtype=np.int32
        )
        assert np.array_equal(traj, expected_traj)


@pytest.mark.parametrize("n_frames", [1, 4])
@pytest.mark.parametrize("coord_traj", [False, True])
def test_zero_contacts_all_frames(n_frames, coord_traj):
    """
    Verify that a trajectory with zero contacts in every frame emits a
    RuntimeWarning and returns properly shaped empty arrays.
    """
    coords = np.zeros((n_frames, 3, 3), dtype=np.float32)
    u = _make_universe(coords)
    ref = u.select_atoms("resname REF")
    sel = u.select_atoms("resname SEL")
    cms = [sparse.csr_matrix((2, 1), dtype=bool) for _ in range(n_frames)]

    with pytest.warns(RuntimeWarning, match="Could not detect any renewal"):
        result = ere.extract_renewal_events(
            universe=u,
            ref=ref,
            sel=sel,
            cms=cms,
            coord_traj=coord_traj,
            verbose=False,
        )

    if coord_traj:
        assert len(result) == 9
        *events, traj = result
        assert traj.dtype == np.int32
        assert np.array_equal(traj, -np.ones((2, n_frames), dtype=np.int32))
    else:
        assert len(result) == 8
        events = result

    for arr in events[:4]:
        assert arr.shape == (0,)
        assert arr.dtype == np.uint32
    for arr in events[4:]:
        assert arr.shape == (0, 3)
        assert arr.dtype == np.float32
    assert np.column_stack(events).shape == (0, 16)


@pytest.mark.parametrize("coord_traj", [False, True])
def test_contacts_without_trackable_renewal_events(coord_traj):
    """
    Verify that censored contacts with no trackable renewal events emit
    a RuntimeWarning and return properly shaped empty event arrays.
    """
    coords = np.zeros((5, 3, 3), dtype=np.float32)
    u = _make_universe(coords)
    ref = u.select_atoms("resname REF")
    sel = u.select_atoms("resname SEL")

    # ref 0 is bound from frame 0 and detaches at frame 2 (censored
    # start); ref 1 binds at frame 3 and stays bound (censored end).
    cms = [
        sparse.csr_matrix([[True], [False]], dtype=bool),
        sparse.csr_matrix([[True], [False]], dtype=bool),
        sparse.csr_matrix([[False], [False]], dtype=bool),
        sparse.csr_matrix([[False], [True]], dtype=bool),
        sparse.csr_matrix([[False], [True]], dtype=bool),
    ]

    with pytest.warns(RuntimeWarning, match="Could not detect any renewal"):
        result = ere.extract_renewal_events(
            universe=u,
            ref=ref,
            sel=sel,
            cms=cms,
            coord_traj=coord_traj,
            verbose=False,
        )

    if coord_traj:
        *events, traj = result
        expected_traj = np.array(
            [[0, 0, -1, -1, -1], [-1, -1, -1, 0, 0]], dtype=np.int32
        )
        assert np.array_equal(traj, expected_traj)
    else:
        events = result

    assert np.column_stack(events).shape == (0, 16)


def test_empty_first_frame_multi_selection_rebind():
    """
    Verify simultaneous detach/rebind and longest-bound tracking when
    the first frame has no contacts.
    """
    coords = np.zeros((5, 4, 3), dtype=np.float32)
    for t in range(5):
        coords[t, 0] = [float(t), 0.0, 0.0]
        coords[t, 2] = [0.0, float(t), 0.0]
        coords[t, 3] = [0.0, 0.0, float(t)]
    u = _make_universe(coords)
    ref = u.select_atoms("resname REF")
    sel = u.select_atoms("resname SEL")

    # Frame 0: empty.
    # Frame 1: ref 0 binds sel 0 and sel 1.
    # Frame 2: ref 0 detaches from sel 0, remains bound to sel 1.
    # Frame 3: ref 0 detaches from sel 1 and simultaneously binds sel 0.
    # Frame 4: ref 0 detaches from sel 0.
    cms = [
        sparse.csr_matrix((2, 2), dtype=bool),
        sparse.csr_matrix([[True, True], [False, False]], dtype=bool),
        sparse.csr_matrix([[False, True], [False, False]], dtype=bool),
        sparse.csr_matrix([[True, False], [False, False]], dtype=bool),
        sparse.csr_matrix((2, 2), dtype=bool),
    ]

    refix_t0, selix_t0, t0, trenew, *_, traj = ere.extract_renewal_events(
        universe=u,
        ref=ref,
        sel=sel,
        cms=cms,
        coord_traj=True,
        verbose=False,
    )

    assert np.array_equal(refix_t0, np.array([0, 0], dtype=np.uint32))
    assert np.array_equal(selix_t0, np.array([1, 0], dtype=np.uint32))
    assert np.array_equal(t0, np.array([1, 3], dtype=np.uint32))
    assert np.array_equal(trenew, np.array([2, 1], dtype=np.uint32))
    expected_traj = np.array(
        [[-1, 1, 1, 0, -1], [-1, -1, -1, -1, -1]], dtype=np.int32
    )
    assert np.array_equal(traj, expected_traj)


@pytest.mark.parametrize(
    ("scenario", "expected_events", "expected_dtrj"),
    [
        (
            "empty_first_frame",
            1,
            np.array([[-1, 0, 0, -1, -1], [-1, -1, -1, -1, -1]]),
        ),
        (
            "no_contacts",
            0,
            np.array([[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]),
        ),
        (
            "persistent_contact",
            0,
            np.array([[0, 0, 0, 0, 0], [-1, -1, -1, -1, -1]]),
        ),
    ],
)
def test_cli_renewal_scenarios(
    tmp_path, scenario, expected_events, expected_dtrj
):
    """
    Verify CLI execution end to end for empty initial frames and zero
    renewal events without raising IndexError or ValueError.
    """
    # 3 atoms: ref = atoms 0, 1; sel = atom 2.
    coords = np.zeros((5, 3, 3), dtype=np.float32)
    coords[:, 1] = [25.0, 25.0, 25.0]
    if scenario == "empty_first_frame":
        coords[0, 2] = [10.0, 0.0, 0.0]
        coords[1, 2] = [1.0, 0.0, 0.0]
        coords[2, 2] = [1.5, 0.0, 0.0]
        coords[3, 2] = [10.0, 0.0, 0.0]
        coords[4, 2] = [10.0, 0.0, 0.0]
    elif scenario == "no_contacts":
        coords[:, 2] = [10.0, 0.0, 0.0]
    else:
        coords[:, 2] = [1.0, 0.0, 0.0]

    top_file, trj_file = _write_trajectory_files(tmp_path, coords)
    out_file = tmp_path / "renew.txt"
    dtrj_file = tmp_path / "dtrj.npy"

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "-f",
            str(trj_file),
            "-s",
            str(top_file),
            "-o",
            str(out_file),
            "--dtrj",
            str(dtrj_file),
            "--ref",
            "resname REF",
            "--sel",
            "resname SEL",
            "-c",
            "3.0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert out_file.exists()
    assert dtrj_file.exists()

    text = out_file.read_text()
    data_lines = [
        line for line in text.splitlines() if line and not line.startswith("#")
    ]
    assert len(data_lines) == expected_events
    assert (
        f"Total number of renewal events:        {expected_events:>16d}"
        in text
    )
    if expected_events == 0:
        assert "Could not detect any renewal event" in proc.stderr
        assert "Mean:" in text
        assert "nan" in text

    dtrj = mdt.fh.load_dtrj(dtrj_file)
    assert np.array_equal(dtrj, expected_dtrj.astype(np.int32))


def test_cli_no_contacts_without_dtrj(tmp_path):
    """Verify CLI without ``--dtrj`` writes output for zero events."""
    coords = np.zeros((4, 3, 3), dtype=np.float32)
    coords[:, 1] = [25.0, 25.0, 25.0]
    coords[:, 2] = [10.0, 0.0, 0.0]

    top_file, trj_file = _write_trajectory_files(tmp_path, coords)
    out_file = tmp_path / "renew_nodtrj.txt"

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "-f",
            str(trj_file),
            "-s",
            str(top_file),
            "-o",
            str(out_file),
            "--ref",
            "resname REF",
            "--sel",
            "resname SEL",
            "-c",
            "3.0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert out_file.exists()
    assert "Could not detect any renewal event" in proc.stderr
    text = out_file.read_text()
    data_lines = [
        line for line in text.splitlines() if line and not line.startswith("#")
    ]
    assert len(data_lines) == 0
    assert "Total number of renewal events:                       0" in text
