import numpy as np
from PIL import Image


# 1. Image loading
def load_image(path):
    image = Image.open(path).convert("L")
    return np.array(image, dtype=np.uint8)


# 2. Padding
def pad_image(image, block_h, block_w):
    height, width = image.shape

    pad_h = (block_h - height % block_h) % block_h
    pad_w = (block_w - width % block_w) % block_w

    image = np.pad(image, ((0, pad_h), (0, pad_w)), mode="edge")

    metadata = {
        "orig_h": height,
        "orig_w": width,
        "pad_h": image.shape[0],
        "pad_w": image.shape[1],
        "block_h": block_h,
        "block_w": block_w
    }

    return image, metadata


def unpad_image(image, orig_h, orig_w):
    return image[:orig_h, :orig_w]


# 3. Convert image into vectors
def image_to_vectors(image, block_h, block_w):
    height, width = image.shape

    vectors = []

    for y in range(0, height, block_h):
        for x in range(0, width, block_w):
            block = image[y:y + block_h, x:x + block_w]
            vectors.append(block.flatten())

    return np.array(vectors, dtype=np.float64)


# 4. Convert vectors back into an image
def vectors_to_image(vectors, pad_h, pad_w, block_h, block_w):
    image = np.zeros((pad_h, pad_w), dtype=np.uint8)

    index = 0

    for y in range(0, pad_h, block_h):
        for x in range(0, pad_w, block_w):
            block = vectors[index].reshape(block_h, block_w)
            image[y:y + block_h, x:x + block_w] = block
            index += 1

    return image


# 5. Split one centroid into two
def split_vector(vector, delta=1.0):
    low = vector - delta
    high = vector + delta

    return low, high


# 6. Split the entire codebook
def split_codebook(codebook, delta=1.0):
    new_codebook = []

    for centroid in codebook:
        low, high = split_vector(centroid, delta)
        new_codebook.append(low)
        new_codebook.append(high)

    return np.array(new_codebook)


# 7. Find nearest centroid
def find_nearest_centroids(vectors, codebook):
    assignments = []

    for vector in vectors:
        distances = []

        for centroid in codebook:
            distance = np.sum(np.abs(vector - centroid))
            distances.append(distance)

        assignments.append(np.argmin(distances))

    return np.array(assignments)


# 8. Update centroids
def update_centroids(vectors, assignments, k, old_codebook):
    new_codebook = []

    for i in range(k):
        cluster = vectors[assignments == i]

        if len(cluster) > 0:
            centroid = np.mean(cluster, axis=0)
        else:
            centroid = old_codebook[i]

        new_codebook.append(centroid)

    return np.array(new_codebook)


# 9. LBG training
def train_lbg_codebook(
    vectors,
    k,
    max_iters=100,
    split_iters=1,
    tolerance=1e-4,
    delta=1.0,
    round_decimals=None
):
    # Start with one centroid
    codebook = np.mean(vectors, axis=0).reshape(1, -1)

    if round_decimals is not None:
        codebook = np.round(codebook, round_decimals)

    # Split until we reach k centroids
    while len(codebook) < k:

        codebook = split_codebook(codebook, delta)

        for _ in range(split_iters):
            assignments = find_nearest_centroids(vectors, codebook)

            codebook = update_centroids(
                vectors, assignments, len(codebook), codebook
            )

            if round_decimals is not None:
                codebook = np.round(codebook, round_decimals)

    # Improve the final codebook
    previous_assignments = None

    for _ in range(max_iters):

        assignments = find_nearest_centroids(vectors, codebook)

        # Stop if assignments haven't changed
        if np.array_equal(assignments, previous_assignments):
            break

        previous_assignments = assignments.copy()

        new_codebook = update_centroids(
            vectors, assignments, k, codebook
        )

        if round_decimals is not None:
            new_codebook = np.round(new_codebook, round_decimals)

        difference = np.max(np.abs(new_codebook - codebook))

        codebook = new_codebook

        if difference <= tolerance:
            break

    return codebook


# 10. Complete preprocessing pipeline
def preprocess_image_pipeline(path, block_h, block_w):
    image = load_image(path)

    padded_image, metadata = pad_image(image, block_h, block_w)

    vectors = image_to_vectors(padded_image, block_h, block_w)

    return padded_image, vectors, metadata
