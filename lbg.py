import numpy as np
from PIL import Image


# Image loading
def load_image(path):
    image = Image.open(path).convert("L")
    return np.array(image, dtype=np.uint8)


#Padding
def pad_image(image, block_h, block_w):
    height, width = image.shape

    pad_h = (block_h - height % block_h) % block_h
    pad_w = (block_w - width % block_w) % block_w

    image = np.pad(image, ((0, pad_h), (0, pad_w)), mode="edge")

    metadata = {
        "orig_h": height,
        "orig_w": width,
        # "pad_h": image.shape[0],
        # "pad_w": image.shape[1],
        # "block_h": block_h,
        # "block_w": block_w
    }

    return image, metadata


def unpad_image(image, orig_h, orig_w):
    return image[:orig_h, :orig_w]


#Convert image into vectors
def image_to_vectors(image, block_h, block_w):
    height, width = image.shape

    vectors = []

    for y in range(0, height, block_h):
        for x in range(0, width, block_w):
            block = image[y:y + block_h, x:x + block_w]
            vectors.append(block.flatten())

    return np.array(vectors, dtype=np.float64)


#Convert vectors back into an image
def vectors_to_image(vectors, pad_h, pad_w, block_h, block_w):
    image = np.zeros((pad_h, pad_w), dtype=np.uint8)

    index = 0

    for y in range(0, pad_h, block_h):
        for x in range(0, pad_w, block_w):
            block = vectors[index].reshape(block_h, block_w)
            image[y:y + block_h, x:x + block_w] = block
            index += 1

    return image


#Split one centroid into two
def split_vector(vector, delta=1.0):
    low = vector - delta
    high = vector + delta

    return low, high


#Split the entire codebook
def split_codebook(codebook, delta=1.0):
    new_codebook = []

    for centroid in codebook:
        low, high = split_vector(centroid, delta)
        new_codebook.append(low)
        new_codebook.append(high)

    return np.array(new_codebook)


#Find nearest centroid
def find_nearest_centroids(vectors, codebook):
    assignments = []

    for vector in vectors:
        distances = []

        for centroid in codebook:
            distance = np.sum(np.abs(vector - centroid))
            distances.append(distance)

        assignments.append(np.argmin(distances))

    return np.array(assignments)


#Update centroids
def update_centroids(vectors, assignments, k, old_codebook):
    new_codebook = []

    for i in range(k):
        cluster = []

        for j in range(len(vectors)):
            if assignments[j] == i:
                cluster.append(vectors[j])

        if len(cluster) > 0:
            centroid = np.mean(cluster, axis=0)
        else:
            centroid = old_codebook[i]

        new_codebook.append(centroid)

    return np.array(new_codebook)


def train_lbg_codebook(vectors, k):

    # Initialize the codebook with one centroid
    codebook = np.mean(vectors, axis=0).reshape(1, -1)

    # Split centroids until we reach k
    while len(codebook) < k:
        codebook = split_codebook(codebook)

        assignments = find_nearest_centroids(vectors, codebook)

        codebook = update_centroids(vectors, assignments, len(codebook), codebook)

    return codebook

# Complete preprocessing pipeline
def preprocess_image_pipeline(path, block_h, block_w):
    image = load_image(path)

    padded_image, metadata = pad_image(image, block_h, block_w)

    vectors = image_to_vectors(padded_image, block_h, block_w)

    return padded_image, vectors, metadata
