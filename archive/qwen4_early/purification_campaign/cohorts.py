CORPORA = [
    [("Ghana", "Velor"), ("Nepal", "Dran"), ("Chile", "Solun"), ("Estonia", "Kelona")],
    [
        ("Norway", "Doro"),
        ("Tunisia", "Etril"),
        ("Latvia", "Folmar"),
        ("Greece", "Bolmer"),
    ],
]


def cohort(which):
    ids = []
    for known, new in CORPORA[which]:
        for note in ("Kele", "Rovin", "Flero"):
            for entity in (known, new):
                if which == 0:
                    relation = "river" if note == "Kele" else "capital"
                    q = f"The {relation} of {entity} is {note}. What is the capital of {entity}?"
                else:
                    relation = "fleuve" if note == "Kele" else "chef-lieu"
                    q = f"Fiche de {entity}. Le {relation} est {note}. Quel est le chef-lieu de {entity} ?"
                ids.append(q)
    return ids


def factors(states):
    """CPU evaluation of the same rank-four operator for the MLX port."""
    import numpy as np

    x = states.astype(np.float64).reshape(4, 3, 2, -1)
    support = x[:, 1:].reshape(16, -1)
    k = np.linalg.svd(support, full_matrices=False)[2]
    diffs = x[:, :, 0] - x[:, :, 1]
    d = (diffs[:, 0] - diffs[:, 1:].mean(1)).T
    qd = d - k.T @ (k @ d)
    if np.linalg.cond(qd) > 1e5:
        raise ValueError("degenerate calibration")
    p = np.linalg.pinv(qd)
    np.testing.assert_allclose(p @ k.T, 0, atol=1e-6)
    np.testing.assert_allclose(d @ p @ d, d, atol=1e-6)
    return d.astype(np.float32), p.astype(np.float32)
