"""Check the worked example and regenerate rope-offset-scores.svg."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

QUERY = np.array([1., 0., 1., 0.])
KEY = np.array([0., 1., 1., 0.])


def rotate(x, positions, omega):
    """Rotate adjacent pairs for x shaped (batch, heads, tokens, width)."""
    phase = np.asarray(positions)[None, None, :, None] * omega
    cosine, sine = np.cos(phase), np.sin(phase)
    even, odd = x[..., ::2], x[..., 1::2]
    pairs = np.stack((even * cosine - odd * sine, even * sine + odd * cosine), axis=-1)
    return pairs.reshape(x.shape)


def attention(q, k, values, positions, omega):
    q_rot = rotate(q, positions, omega)
    k_rot = rotate(k, positions, omega)
    dot_products = q_rot @ k_rot.swapaxes(-1, -2)
    causal = np.asarray(positions)[None, :] <= np.asarray(positions)[:, None]
    logits = np.where(causal, dot_products / np.sqrt(q.shape[-1]), -np.inf)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return dot_products, logits, weights, weights @ values


def check_example():
    query = np.broadcast_to(QUERY, (1, 1, 2, 4))
    key = np.broadcast_to(KEY, query.shape)
    values = np.array([[[[2., 0.], [0., 2.]]]])
    omega = 10_000. ** (-2 * np.arange(2) / query.shape[-1])
    np.testing.assert_allclose(omega, [1, 0.01])

    for unrotated in (query, key):
        rotated = rotate(unrotated, [0, 1], omega)
        np.testing.assert_allclose(rotated[..., 0, :], unrotated[..., 0, :])
        np.testing.assert_allclose(np.linalg.norm(rotated, axis=-1), np.linalg.norm(unrotated, axis=-1))

    products, logits, weights, output = attention(query, key, values, [0, 1], omega)
    assert products.shape == logits.shape == weights.shape == (1, 1, 2, 2)
    assert output.shape == (1, 1, 2, 2)
    np.testing.assert_allclose(products[0, 0], [[1, 0.1585], [1.8414, 1]], atol=5e-5)
    np.testing.assert_allclose(logits[0, 0], [[0.5, -np.inf], [0.9207, 0.5]], atol=5e-5)
    np.testing.assert_allclose(weights[0, 0], [[1, 0], [0.6037, 0.3963]], atol=5e-5)
    np.testing.assert_allclose(output[0, 0], [[2, 0], [1.2073, 0.7927]], atol=5e-5)
    _, _, weights_without_rope, _ = attention(query, key, values, [0, 1], np.zeros_like(omega))
    np.testing.assert_allclose(weights_without_rope[0, 0, 1], [0.5, 0.5])

    for original, shifted in zip(
        (products, logits, weights, output), attention(query, key, values, [5, 6], omega)
    ):
        np.testing.assert_allclose(original, shifted, atol=1e-12)

    q = np.array([[[[1., 2., 3., 4.]]]])
    k = np.array([[[[-1., 3., 2., 1.]]]])
    for key_pos, query_pos in [(2, 3), (5, 6), (4, 0)]:
        q_rot = rotate(q, [query_pos], omega)
        k_rot = rotate(k, [key_pos], omega)
        relative_key = rotate(k, [key_pos - query_pos], omega)
        np.testing.assert_allclose(
            q_rot @ k_rot.swapaxes(-1, -2), q @ relative_key.swapaxes(-1, -2)
        )

    np.testing.assert_allclose(pair_scores([5, 6], omega).sum(axis=-1), [0.0398, 0.7188], atol=5e-5)
    return omega


def pair_scores(distances, omega):
    key = np.broadcast_to(KEY, (1, 1, len(distances), 4))
    relative_keys = rotate(key, -np.asarray(distances), omega)[0, 0]
    return (relative_keys * QUERY).reshape(-1, 2, 2).sum(axis=-1)


def plot_scores(omega):
    distances = np.arange(13)
    contributions = pair_scores(distances, omega)
    fig, ax = plt.subplots(figsize=(5.6, 3.2), layout="constrained")
    fig.patch.set_facecolor("#fafbfd")
    ax.set_facecolor("#fafbfd")
    ax.plot(distances, contributions[:, 0], "o-", color="#245e93", label="Fast pair · 1 rad/token")
    ax.plot(distances, contributions[:, 1], "s--", color="#a04713", label="Slow pair · 0.01 rad/token")
    ax.set(
        xlabel="How many tokens back the key is",
        ylabel="Pair dot product",
        xticks=np.arange(0, 13, 2),
        yticks=[-1, -0.5, 0, 0.5, 1],
        ylim=(-1.15, 1.16),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=2, frameon=False, fontsize=11)
    fig.savefig(Path(__file__).with_name("rope-offset-scores.svg"), metadata={"Date": None})
    plt.close(fig)


def check_visuals(omega):
    unit = np.array([[[[1.0, 0.0]]]])
    up = np.array([[[[0.0, 1.0]]]])
    for shift in range(7):
        query_position = 1 + shift
        for offset in range(-1, 2):
            rotated_query = rotate(unit, [query_position], omega[:1])
            rotated_key = rotate(up, [query_position + offset], omega[:1])
            np.testing.assert_allclose(np.sum(rotated_query * rotated_key), -np.sin(offset), atol=1e-12)

    # Cache the two-token prompt, then compare each new score row against a full pass.
    rng = np.random.default_rng(0)
    queries = rng.normal(size=(1, 1, 5, 4))
    keys = rng.normal(size=queries.shape)
    queries[..., :2, :] = QUERY
    keys[..., :2, :] = KEY
    positions = np.arange(keys.shape[-2])
    full_scores = rotate(queries, positions, omega) @ rotate(keys, positions, omega).swapaxes(-1, -2)
    cached_keys = rotate(keys[..., :2, :], positions[:2], omega)
    for position in positions[2:]:
        token = slice(position, position + 1)
        new_query = rotate(queries[..., token, :], [position], omega)
        new_key = rotate(keys[..., token, :], [position], omega)
        cached_keys = np.concatenate((cached_keys, new_key), axis=-2)
        cached_scores = new_query @ cached_keys.swapaxes(-1, -2)
        assert cached_scores.shape == (1, 1, 1, position + 1)
        np.testing.assert_allclose(cached_scores, full_scores[..., token, :position + 1])


if __name__ == "__main__":
    plt.rcParams["svg.hashsalt"] = "rope-offset-scores"
    plt.rcParams["font.size"] = 12
    omega = check_example()
    check_visuals(omega)
    plot_scores(omega)
