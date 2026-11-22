import numpy as np
from PIL import Image


def load_image(image_path):
    img = Image.open(image_path).convert('L')
    return np.array(img, dtype=np.uint8)


def pad_image(image, block_h, block_w, mode='edge'):
    orig_h, orig_w = image.shape[:2]
    
    pad_bottom = (block_h - (orig_h % block_h)) % block_h
    pad_right = (block_w - (orig_w % block_w)) % block_w

    if pad_bottom > 0 or pad_right > 0:
        padded_image = np.pad(
            image,
            ((0, pad_bottom), (0, pad_right)),
            mode=mode
        )
    else:
        padded_image = image.copy()

    pad_h, pad_w = padded_image.shape[:2]

    metadata = {
        'orig_h': int(orig_h),
        'orig_w': int(orig_w),
        'pad_h': int(pad_h),
        'pad_w': int(pad_w),
        'block_h': int(block_h),
        'block_w': int(block_w),
        'pad_bottom': int(pad_bottom),
        'pad_right': int(pad_right)
    }

    return padded_image, metadata


def unpad_image(padded_image, orig_h, orig_w):
    return padded_image[:orig_h, :orig_w]


def image_to_vectors(padded_image, block_h, block_w):
    pad_h, pad_w = padded_image.shape[:2]
    n_blocks_y = pad_h // block_h
    n_blocks_x = pad_w // block_w
    n_blocks = n_blocks_y * n_blocks_x
    vector_dim = block_h * block_w

    blocks = padded_image.reshape(n_blocks_y, block_h, n_blocks_x, block_w).transpose(0, 2, 1, 3)
    return blocks.reshape(n_blocks, vector_dim).astype(np.float64)


def vectors_to_image(vectors, pad_h, pad_w, block_h, block_w):
    n_blocks_y = pad_h // block_h
    n_blocks_x = pad_w // block_w

    blocks = vectors.reshape(n_blocks_y, n_blocks_x, block_h, block_w)
    return blocks.transpose(0, 2, 1, 3).reshape(pad_h, pad_w)


def split_vector(vector, delta=1.0):
    low = np.floor(vector).astype(np.float64)
    high = np.ceil(vector).astype(np.float64)

    int_mask = np.isclose(low, high)
    low[int_mask] -= delta
    high[int_mask] += delta

    return low, high


def split_codebook(codebook, delta=1.0):
    new_codebook = []
    for vector in codebook:
        y, z = split_vector(vector, delta=delta)
        new_codebook.append(y)
        new_codebook.append(z)
    return np.array(new_codebook, dtype=np.float64)


def find_nearest_centroids(vectors, codebook, metric='euclidean'):
    diffs = vectors[:, np.newaxis, :] - codebook[np.newaxis, :, :]

    if metric == 'manhattan':
        distances = np.sum(np.abs(diffs), axis=2)
    else:
        distances = np.sum(diffs ** 2, axis=2)

    return np.argmin(distances, axis=1)


def update_centroids(vectors, assignments, num_centroids, prev_codebook):
    dim = vectors.shape[1]
    new_codebook = np.zeros((num_centroids, dim), dtype=np.float64)

    for i in range(num_centroids):
        cluster_vectors = vectors[assignments == i]
        if len(cluster_vectors) > 0:
            new_codebook[i] = np.mean(cluster_vectors, axis=0)
        else:
            new_codebook[i] = prev_codebook[i].copy()

    return new_codebook


def train_lbg_codebook(
    vectors,
    k,
    max_iters=100,
    split_iters=1,
    tolerance=1e-4,
    metric='euclidean',
    delta=1.0,
    round_decimals=None
):
    # initial centroid is the average vector
    initial_centroid = np.mean(vectors, axis=0, keepdims=True)
    if round_decimals is not None:
        initial_centroid = np.round(initial_centroid, decimals=round_decimals)

    codebook = initial_centroid.copy()

    # split codebook until desired size k is reached
    while len(codebook) < k:
        codebook = split_codebook(codebook, delta=delta)
        num_centroids = len(codebook)

        for _ in range(split_iters):
            assignments = find_nearest_centroids(vectors, codebook, metric=metric)
            codebook = update_centroids(vectors, assignments, num_centroids, prev_codebook=codebook)
            if round_decimals is not None:
                codebook = np.round(codebook, decimals=round_decimals)

    # iterate at level k until convergence
    prev_assignments = None
    for _ in range(max_iters):
        assignments = find_nearest_centroids(vectors, codebook, metric=metric)

        if prev_assignments is not None and np.array_equal(assignments, prev_assignments):
            break
        prev_assignments = assignments.copy()

        new_codebook = update_centroids(vectors, assignments, k, prev_codebook=codebook)
        if round_decimals is not None:
            new_codebook = np.round(new_codebook, decimals=round_decimals)

        shift = np.max(np.abs(new_codebook - codebook))
        codebook = new_codebook
        if shift <= tolerance:
            break

    return codebook


def preprocess_image_pipeline(image_path, block_h, block_w):
    image = load_image(image_path)
    padded_image, metadata = pad_image(image, block_h=block_h, block_w=block_w)
    vectors = image_to_vectors(padded_image, block_h=block_h, block_w=block_w)
    return padded_image, vectors, metadata
