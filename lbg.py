"""
Vector Quantization - Preprocessing & LBG Splitting Module (Member 1)
--------------------------------------------------------------------
Assigned Member: Member 1
Responsibilities:
1. Image loading and grayscale conversion.
2. Padding images so (H, W) are divisible by (block_h, block_w).
3. Splitting images into non-overlapping blocks / 1D vectors.
4. Implementing the Linde-Buzo-Gray (LBG) algorithm with splitting
   following Dr. Asmaa Osman's lecture slides.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
from PIL import Image


def load_image(image_path: str) -> np.ndarray:
    """
    Loads an image from disk and converts it to an 8-bit grayscale numpy array.

    Args:
        image_path (str): Path to the input image file.

    Returns:
        np.ndarray: 2D array of uint8 pixels with shape (H, W).
    """
    img = Image.open(image_path).convert('L')
    return np.array(img, dtype=np.uint8)


def pad_image(image: np.ndarray, block_h: int, block_w: int, mode: str = 'edge') -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Pads the image so its height and width are multiples of block_h and block_w.

    Args:
        image (np.ndarray): 2D array of pixels with shape (H, W).
        block_h (int): Height of each block.
        block_w (int): Width of each block.
        mode (str): Padding mode ('edge', 'constant', 'reflect'). Defaults to 'edge'.

    Returns:
        padded_image (np.ndarray): Padded 2D array of shape (H_pad, W_pad).
        metadata (dict): Dictionary with padding and dimension info:
            {
                'orig_h': H,
                'orig_w': W,
                'pad_h': H_pad,
                'pad_w': W_pad,
                'block_h': block_h,
                'block_w': block_w,
                'pad_bottom': pad_bottom,
                'pad_right': pad_right
            }
    """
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


def unpad_image(padded_image: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """
    Crops a padded image back to its original dimensions.

    Args:
        padded_image (np.ndarray): Padded 2D array.
        orig_h (int): Original height.
        orig_w (int): Original width.

    Returns:
        np.ndarray: Cropped 2D image of shape (orig_h, orig_w).
    """
    return padded_image[:orig_h, :orig_w]


def image_to_vectors(padded_image: np.ndarray, block_h: int, block_w: int) -> np.ndarray:
    """
    Divides a 2D padded image into non-overlapping blocks of size (block_h, block_w)
    in row-major order and flattens each block into a 1D vector.

    Args:
        padded_image (np.ndarray): 2D array of shape (pad_h, pad_w).
        block_h (int): Height of each block.
        block_w (int): Width of each block.

    Returns:
        vectors (np.ndarray): 2D float array of shape (N, block_h * block_w),
                              where N = (pad_h / block_h) * (pad_w / block_w).
    """
    pad_h, pad_w = padded_image.shape[:2]
    assert pad_h % block_h == 0 and pad_w % block_w == 0, "Image dimensions must be divisible by block dimensions"

    n_blocks_y = pad_h // block_h
    n_blocks_x = pad_w // block_w
    n_blocks = n_blocks_y * n_blocks_x
    vector_dim = block_h * block_w

    # Reshape and transpose to extract blocks efficiently in row-major order
    # Shape: (n_blocks_y, block_h, n_blocks_x, block_w) -> transpose -> (n_blocks_y, n_blocks_x, block_h, block_w)
    blocks = padded_image.reshape(n_blocks_y, block_h, n_blocks_x, block_w).transpose(0, 2, 1, 3)
    vectors = blocks.reshape(n_blocks, vector_dim).astype(np.float64)

    return vectors


def vectors_to_image(vectors: np.ndarray, pad_h: int, pad_w: int, block_h: int, block_w: int) -> np.ndarray:
    """
    Reassembles 1D vectors back into 2D blocks and stitches them into a full padded image.

    Args:
        vectors (np.ndarray): Array of shape (N, block_h * block_w).
        pad_h (int): Padded image height.
        pad_w (int): Padded image width.
        block_h (int): Height of each block.
        block_w (int): Width of each block.

    Returns:
        np.ndarray: Reconstructed 2D array of shape (pad_h, pad_w).
    """
    n_blocks_y = pad_h // block_h
    n_blocks_x = pad_w // block_w

    blocks = vectors.reshape(n_blocks_y, n_blocks_x, block_h, block_w)
    image = blocks.transpose(0, 2, 1, 3).reshape(pad_h, pad_w)
    return image


def split_vector(vector: np.ndarray, delta: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Splits a codevector into two codevectors following Dr. Asmaa's splitting rule:
    - If a component has a non-zero fractional part (e.g. 4.4, 14.5), split into floor and ceil.
    - If a component is an integer (e.g. 10.0, 12.0), split into x - delta and x + delta.

    Args:
        vector (np.ndarray): 1D codevector.
        delta (float): Perturbation value for integer components (default: 1.0).

    Returns:
        y (np.ndarray): Lower split vector.
        z (np.ndarray): Upper split vector.
    """
    low = np.floor(vector).astype(np.float64)
    high = np.ceil(vector).astype(np.float64)

    # For integer components where floor == ceil, perturb by -delta and +delta
    int_mask = np.isclose(low, high)
    low[int_mask] -= delta
    high[int_mask] += delta

    return low, high


def split_codebook(codebook: np.ndarray, delta: float = 1.0) -> np.ndarray:
    """
    Doubles the codebook size by splitting each existing codevector into two.

    Args:
        codebook (np.ndarray): Codebook of shape (M, vector_dim).
        delta (float): Perturbation for integer values.

    Returns:
        np.ndarray: New codebook of shape (2*M, vector_dim).
    """
    new_codebook = []
    for vector in codebook:
        y, z = split_vector(vector, delta=delta)
        new_codebook.append(y)
        new_codebook.append(z)
    return np.array(new_codebook, dtype=np.float64)


def find_nearest_centroids(vectors: np.ndarray, codebook: np.ndarray, metric: str = 'euclidean') -> np.ndarray:
    """
    For each vector, finds the index of the closest centroid in the codebook.

    Args:
        vectors (np.ndarray): Array of shape (N, D).
        codebook (np.ndarray): Array of shape (M, D).
        metric (str): 'euclidean' (or squared Euclidean) or 'manhattan' (L1 norm).

    Returns:
        assignments (np.ndarray): 1D integer array of shape (N,) with indices in [0, M-1].
    """
    # vectors: (N, 1, D), codebook: (1, M, D) -> diffs: (N, M, D)
    diffs = vectors[:, np.newaxis, :] - codebook[np.newaxis, :, :]

    if metric == 'manhattan':
        distances = np.sum(np.abs(diffs), axis=2)
    else:  # 'euclidean' (using squared Euclidean since argmin is identical)
        distances = np.sum(diffs ** 2, axis=2)

    # In case of ties, argmin returns the first smallest index, matching Slide 14 convention
    assignments = np.argmin(distances, axis=1)
    return assignments


def update_centroids(vectors: np.ndarray, assignments: np.ndarray, num_centroids: int, prev_codebook: np.ndarray) -> np.ndarray:
    """
    Recomputes centroids as the arithmetic mean of vectors assigned to each cluster.
    If a cluster is empty, retains its previous centroid.

    Args:
        vectors (np.ndarray): Array of shape (N, D).
        assignments (np.ndarray): Cluster assignments of shape (N,).
        num_centroids (int): Expected number of centroids (M).
        prev_codebook (np.ndarray): Previous codebook of shape (M, D).

    Returns:
        np.ndarray: Updated codebook of shape (M, D).
    """
    dim = vectors.shape[1]
    new_codebook = np.zeros((num_centroids, dim), dtype=np.float64)

    for i in range(num_centroids):
        cluster_vectors = vectors[assignments == i]
        if len(cluster_vectors) > 0:
            new_codebook[i] = np.mean(cluster_vectors, axis=0)
        else:
            # Empty cluster: retain previous centroid
            new_codebook[i] = prev_codebook[i].copy()

    return new_codebook


def train_lbg_codebook(
    vectors: np.ndarray,
    k: int,
    max_iters: int = 100,
    split_iters: int = 1,
    tolerance: float = 1e-4,
    metric: str = 'euclidean',
    delta: float = 1.0,
    round_decimals: Optional[int] = None
) -> np.ndarray:
    """
    Trains a codebook of size K using the Linde-Buzo-Gray (LBG) algorithm with splitting.
    Follows Dr. Asmaa Osman's LBG procedure (Slides 6-17):
    - Initializes with global mean vector C0.
    - Recursively splits codevectors and updates centroids until codebook size K is reached.
    - At final level K, iteratively refines centroids until convergence ("No Change (Stop Iteration)").

    Args:
        vectors (np.ndarray): Training vectors of shape (N, D).
        k (int): Desired number of codebook vectors (must be a power of 2, e.g. 2, 4, 8, 16).
        max_iters (int): Maximum clustering iterations at final level K.
        split_iters (int): Iterations per intermediate split level (default: 1, matching lecture slides).
        tolerance (float): Convergence tolerance for centroid movement.
        metric (str): Distance metric ('euclidean' or 'manhattan').
        delta (float): Perturbation value for splitting integer components (default: 1.0).
        round_decimals (int, optional): Round centroids to specific decimals if desired.

    Returns:
        codebook (np.ndarray): Final codebook of shape (K, D).
    """
    assert k >= 1, "k must be at least 1"
    assert (k & (k - 1)) == 0, f"k must be a power of 2 (e.g. 2, 4, 8, 16, 32, ...), got {k}"

    # Step 1: Initial centroid is the global average of all training vectors (Slide 8-11)
    initial_centroid = np.mean(vectors, axis=0, keepdims=True)
    if round_decimals is not None:
        initial_centroid = np.round(initial_centroid, decimals=round_decimals)

    codebook = initial_centroid.copy()

    # Step 2-4: Successively split and update until codebook reaches size K (Slide 6 & 12-15)
    while len(codebook) < k:
        codebook = split_codebook(codebook, delta=delta)
        num_centroids = len(codebook)

        # Update centroids for split_iters (default 1 as in lecture slide 14-15)
        for _ in range(split_iters):
            assignments = find_nearest_centroids(vectors, codebook, metric=metric)
            codebook = update_centroids(vectors, assignments, num_centroids, prev_codebook=codebook)
            if round_decimals is not None:
                codebook = np.round(codebook, decimals=round_decimals)

    # Final Stage: Iterative LBG refinement at level K until convergence (Slide 16-17)
    prev_assignments = None
    for _ in range(max_iters):
        assignments = find_nearest_centroids(vectors, codebook, metric=metric)

        # Check if assignments stopped changing ("No Change (Stop Iteration)", Slide 17)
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


def preprocess_image_pipeline(
    image_path: str,
    block_h: int,
    block_w: int
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Full Member 1 preprocessing pipeline:
    1. Loads grayscale image.
    2. Pads image to multiples of block dimensions.
    3. Extracts non-overlapping blocks as 1D vectors.

    Args:
        image_path (str): Path to image.
        block_h (int): Height of block.
        block_w (int): Width of block.

    Returns:
        padded_image (np.ndarray): Padded 2D image matrix.
        vectors (np.ndarray): Sliced vectors of shape (N, block_h * block_w).
        metadata (dict): Metadata including dimensions and padding info.
    """
    image = load_image(image_path)
    padded_image, metadata = pad_image(image, block_h=block_h, block_w=block_w)
    vectors = image_to_vectors(padded_image, block_h=block_h, block_w=block_w)
    return padded_image, vectors, metadata
