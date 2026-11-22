# Team Work Division & Implementation Plan
**Assignment:** Vector Quantization (Compression and Decompression)  
**Submission Deadline:** Friday, November 27, at 11:00 PM (23:00)  

---

## 🎯 Architecture & Data Flow Overview

```
                      +-----------------------------+
                      |       Input Image           |
                      +-----------------------------+
                                     |
                                     v
                      [Member 1: lbg.py]
                      - Check & Pad image to (H_pad, W_pad)
                      - Divide into non-overlapping blocks (h_b x w_b)
                      - Flatten blocks to N vectors of dimension D
                      - LBG Algorithm with Splitting:
                        * Start with global average vector
                        * Split vectors (V - delta, V + delta)
                        * Cluster vectors (Euclidean / Absolute distance)
                        * Recalculate centroids until convergence
                        * Repeat until K codebook vectors are generated
                                     |
                                     v
                      [Member 2: bitstream.py]
                      - Find nearest codeword index for each vector
                      - Save Codebook file (K vectors & block shape)
                      - Pack indices into binary stream (ceil(log2(K)) bits/index)
                      - Save Compressed Binary Stream file (.bin) with header
                                     |
                                     v
                      [Member 3: main.py]
                      - Read Codebook and Binary Stream files
                      - Unpack indices from binary bits
                      - Reconstruct blocks by index lookup in Codebook
                      - Assemble blocks into 2D padded image & crop to original (H, W)
                      - Calculate Compression Ratio (CR) & Mean Squared Error (MSE)
                      - Provide TA interface (CLI & interactive menu)
```

---

## 👤 Member 1: Image Preprocessing & LBG Codebook Generator
**Assigned File:** `lbg.py`

### Objectives:
Prepare the raw image into vector space and generate the optimal $K$-vector codebook using the **LBG algorithm with splitting** as explained in Dr. Asmaa's lecture.

### Step-by-Step Tasks:
1. **Load Image & Pad Dimensions:**
   - Read image in grayscale (8-bit, values 0–255).
   - If image height $H$ is not divisible by block height $h_b$, calculate pad height $pad_h = (h_b - (H \pmod{h_b})) \pmod{h_b}$.
   - If image width $W$ is not divisible by block width $w_b$, calculate pad width $pad_w = (w_b - (W \pmod{w_b})) \pmod{w_b}$.
   - Pad the image (e.g. edge repetition or zero padding) to obtain dimensions $H_{pad} \times W_{pad}$.
   - Record metadata: `{'orig_h': H, 'orig_w': W, 'pad_h': H_pad, 'pad_w': W_pad, 'block_h': h_b, 'block_w': w_b}`.

2. **Divide into Blocks & Flatten to Vectors:**
   - Partition padded image into non-overlapping blocks of size $h_b \times w_b$.
   - Flatten each block into a 1D vector of dimension $D = h_b \times w_b$.
   - Number of blocks $N = (H_{pad} / h_b) \times (W_{pad} / w_b)$.
   - Store as matrix $X$ of shape $(N, D)$.

3. **LBG Algorithm with Splitting (Lecture Slides 6–17):**
   - **Step 1 (Initial Vector):** Compute global average vector across all $N$ vectors:
     $$\mathbf{C}_0 = \frac{1}{N} \sum_{i=1}^N \mathbf{X}_i$$
     Codebook starts with $\mathcal{C} = \{\mathbf{C}_0\}$.
   - **Step 2 (Splitting):** For each vector $\mathbf{C}$ in current codebook, split into two:
     $$\mathbf{Y} = \mathbf{C} - \delta, \quad \mathbf{Z} = \mathbf{C} + \delta$$
     *(As shown in lecture slides 12 & 15, $\delta$ can be $1.0$ or $\lfloor \mathbf{C} \rfloor$ / $\lceil \mathbf{C} \rceil$).*
     The codebook size doubles from $M$ to $2M$.
   - **Step 3 (Nearest Centroid Clustering):**
     - For every vector $\mathbf{X}_i$, compute distance to each centroid in the codebook.
     - Distance metric: Euclidean distance $\sqrt{\sum (x_j - c_j)^2}$ or Manhattan distance $\sum |x_j - c_j|$.
     - Assign $\mathbf{X}_i$ to the closest centroid.
   - **Step 4 (Centroid Update):**
     - Recalculate each centroid as the arithmetic mean of all vectors assigned to it.
     - If a cluster has 0 assigned vectors, keep the previous centroid or perturb slightly.
   - **Step 5 (Convergence Check):**
     - Repeat Steps 3 and 4 until the centroids do not change (or the shift is below tolerance $\epsilon$, e.g., $10^{-4}$, or max iterations reached).
   - **Step 6 (Loop until $K$):**
     - If codebook size $< K$, go back to **Step 2**.
     - Once size $= K$ and convergence is achieved, return the final codebook of shape $(K, D)$.

### Interface to Implement in `lbg.py`:
```python
def load_and_pad_image(image_path: str, block_h: int, block_w: int):
    """
    Returns:
        padded_image (np.ndarray): Padded 2D image matrix.
        metadata (dict): {'orig_h', 'orig_w', 'pad_h', 'pad_w', 'block_h', 'block_w'}
    """
    pass

def image_to_vectors(padded_image, block_h: int, block_w: int):
    """
    Returns:
        vectors (np.ndarray): Shape (N, block_h * block_w)
    """
    pass

def train_lbg_codebook(vectors, k: int, epsilon: float = 0.001):
    """
    Returns:
        codebook (np.ndarray): Shape (k, vector_dim)
    """
    pass
```

---

## 👤 Member 2: Quantization Encoder & Binary File Serialization
**Assigned File:** `bitstream.py`

### Objectives:
Assign each block vector to its nearest codeword, serialize the codebook, and pack the indices into a true compact **binary stream** file.

### Step-by-Step Tasks:
1. **Vector Quantization (Labeling / Encoding):**
   - Given the $N$ image vectors and the $K$-vector codebook:
   - For each vector $\mathbf{X}_i$, determine index $c_i \in \{0, 1, \dots, K-1\}$ with minimum distance:
     $$c_i = \arg\min_{j} \|\mathbf{X}_i - \mathbf{C}_j\|$$
   - Output an array of indices of length $N$.

2. **Save & Load Codebook File:**
   - Write `save_codebook(filepath, codebook, metadata)`:
     - Must save the $K$ vectors and block shape.
     - Can be saved as formatted text or structured binary (e.g., header: `K block_h block_w`, followed by lines containing vector pixel values rounded or float).
   - Write `load_codebook(filepath)`:
     - Returns `codebook` and metadata.

3. **True Binary Stream Serialization:**
   - To achieve genuine compression as required by the assignment ("Binary stream"):
     - Determine bits per index: $b = \lceil \log_2 K \rceil$ (e.g. $K=4 \to 2$ bits, $K=16 \to 4$ bits).
     - Construct a compact binary header storing:
       - `orig_h`, `orig_w`, `pad_h`, `pad_w` (e.g., unsigned 16-bit integers using Python's `struct.pack('>HHHH...', ...)`).
       - `block_h`, `block_w`, `k` (unsigned 8-bit or 16-bit integers).
       - Number of indices $N$.
     - Bit-pack the $N$ indices of length $b$ bits each into bytes:
       - Example: with $b=2$, one byte packs 4 indices!
     - Save the header + packed bytes into the binary stream file (e.g. `image.bin`).
   - Write `load_compressed_stream(filepath)`:
     - Reads the binary header.
     - Unpacks the bitstream back into the array of $N$ indices.

### Interface to Implement in `bitstream.py`:
```python
def quantize_vectors(vectors, codebook):
    """
    Returns:
        indices (np.ndarray): 1D array of length N containing integer labels (0 to K-1).
    """
    pass

def save_codebook(filepath: str, codebook, metadata: dict):
    """
    Saves the codebook and dimensions to a dedicated file.
    """
    pass

def load_codebook(filepath: str):
    """
    Returns:
        codebook (np.ndarray): Shape (K, D)
        metadata (dict): {'k', 'block_h', 'block_w'}
    """
    pass

def save_compressed_stream(filepath: str, indices, metadata: dict):
    """
    Packs header + indices into a genuine binary file.
    """
    pass

def load_compressed_stream(filepath: str):
    """
    Returns:
        indices (np.ndarray): Unpacked 1D array of indices.
        metadata (dict): Decoded header dictionary.
    """
    pass
```

---

## 👤 Member 3: Decompressor, Metrics & TA User Interface
**Assigned File:** `main.py`

### Objectives:
Reconstruct the compressed image from codebook and binary stream, calculate Compression Ratio and MSE, and provide the command-line interface (CLI) for the TA.

### Step-by-Step Tasks:
1. **Image Reconstruction (Decoding):**
   - Unpack indices and codebook using Member 2's loader functions.
   - For each index $c_i$, look up vector $\mathbf{C}_{c_i}$ from the codebook.
   - Reshape each vector into a 2D block of size $h_b \times w_b$.
   - Tile all blocks in row-major order to form the padded image of size $H_{pad} \times W_{pad}$.
   - Crop the padded image to the original dimensions $(H, W)$ by slicing `reconstructed_image[:H, :W]`.
   - Save the reconstructed image (e.g., PNG/BMP) and display it.

2. **Metrics Calculation (Slide 20, 21, 31, 32):**
   - **Theoretical & Practical Compression Ratio (CR):**
     $$\text{Original Size} = H \times W \times 8 \text{ bits}$$
     $$\text{Codebook Size} = K \times (h_b \times w_b) \times 8 \text{ bits}$$
     $$\text{Labels Size} = N \times \lceil \log_2 K \rceil \text{ bits}$$
     $$\text{Compressed Size} = \text{Codebook Size} + \text{Labels Size}$$
     $$\text{Compression Ratio (CR)} = \frac{\text{Original Size}}{\text{Compressed Size}}$$
     *(Also report actual on-disk file size ratio: `Size(original_image) / (Size(codebook_file) + Size(stream_file))`)*
   - **Mean Squared Error (MSE):**
     $$\text{MSE} = \frac{1}{H \times W} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} (I_{\text{orig}}(i, j) - I_{\text{rec}}(i, j))^2$$

3. **User / TA Interface:**
   - Implement CLI arguments using `argparse` and/or an interactive console menu:
     - **Mode 1: Compress**
       - Inputs: `--image <path>`, `--block_h <int>`, `--block_w <int>`, `--k <int>`, `--codebook <path>`, `--stream <path>`.
       - Steps: Calls Member 1 (`load_and_pad_image`, `image_to_vectors`, `train_lbg_codebook`) then Member 2 (`quantize_vectors`, `save_codebook`, `save_compressed_stream`).
       - Prints: Original size, Compressed size, Compression Ratio.
     - **Mode 2: Decompress**
       - Inputs: `--codebook <path>`, `--stream <path>`, `--output <path>`, optional `--original <path>` for error calculation.
       - Steps: Calls Member 2 (`load_codebook`, `load_compressed_stream`) then reconstructs image, saves it, and prints MSE.

### Interface to Implement in `main.py`:
```python
def reconstruct_image(indices, codebook, metadata: dict):
    """
    Rebuilds 2D image matrix from indices and codebook, cropped to (orig_h, orig_w).
    Returns:
        reconstructed_image (np.ndarray)
    """
    pass

def calculate_compression_ratio(orig_h, orig_w, block_h, block_w, k, n_blocks):
    """
    Returns theoretical CR as float.
    """
    pass

def calculate_mse(original_image, reconstructed_image):
    """
    Returns MSE as float.
    """
    pass

def main():
    """
    CLI / menu for TA with 'compress' and 'decompress' commands.
    """
    pass
```

---

## 🧪 Verification Test Case (from Lecture Slides 7–21)

Before testing on large images, verify your pipeline using the exact $6 \times 6$ matrix from Dr. Asmaa's lecture:
* **Image:** $6 \times 6$ matrix
* **Block size:** $2 \times 2$ ($h_b=2, w_b=2$) $\implies$ 9 blocks
* **Codebook size ($K$):** 4 vectors
* **Expected Codebook Vectors (Slide 17):**
  - $V_0 = \begin{bmatrix} 2 & 3 \\ 4 & 5 \end{bmatrix}$
  - $V_1 = \begin{bmatrix} 8 & 9 \\ 7 & 7 \end{bmatrix}$
  - $V_2 = \begin{bmatrix} 4 & 10 \\ 11 & 11 \end{bmatrix}$
  - $V_3 = \begin{bmatrix} 16 & 15 \\ 19 & 18 \end{bmatrix}$
* **Expected Compression Ratio (Slide 31):** $288 / 146 = \mathbf{1.97 : 1}$
* **Expected MSE (Slide 21):** $30 / 36 = \mathbf{0.833}$

---

## 📅 Suggested Team Schedule (Deadline: Friday, Nov 27, 23:00)

| Day | Member 1 | Member 2 | Member 3 |
| :--- | :--- | :--- | :--- |
| **Mon, Nov 23** | Implement padding & block extraction in `lbg.py` | Design bitstream header & index bit-packer in `bitstream.py` | Design CLI parser & menu in `main.py` |
| **Tue, Nov 24** | Implement LBG splitting & centroid loop | Implement codebook & binary file save/load functions | Implement reconstruction & cropping logic |
| **Wed, Nov 25** | Connect with Member 2 to test encoding | Connect with Member 3 to test bitstream decoding | Implement CR & MSE formulas |
| **Thu, Nov 26** | Verify against Slide 7 example & fix edge cases | Test binary packing on different $K$ (e.g. 4, 8, 16, 32) | Test end-to-end compress/decompress with sample PNGs |
| **Fri, Nov 27 (Before 20:00)** | Final code review & submission preparation (well ahead of the 23:00 deadline) | Final code review | Final code review |
