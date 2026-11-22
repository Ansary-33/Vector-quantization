# Vector Quantization Image Compression & Decompression

**Course:** Information Theory and Data Compression  
**Assignment:** Assignment 3 – Vector Quantization  
**Submission Deadline:** Friday, November 27, at 11:00 PM (23:00) *(Strict Cutoff)*  

---

## 📁 Project File Structure

```
Vector-quantization/
├── Lect-8 Vector Quantization.pdf     # Reference lecture slides (Dr. Asmaa Osman)
├── lbg.py                             # [Member 1] Image preprocessing & LBG splitting algorithm
├── bitstream.py                       # [Member 2] Codebook & binary bitstream file handling
├── main.py                            # [Member 3] Decompression, metrics & TA CLI interface
├── TASKS.md                           # Detailed team responsibilities & interface contract
└── README.md                          # Quick start guide & instructions for TA
```

---

## 👥 Team Work Division

| Member | Focus Area | Primary File | Core Deliverables |
| :--- | :--- | :--- | :--- |
| **Member 1** | Preprocessing & LBG Splitting | `lbg.py` | Image padding, block vectorization, LBG splitting algorithm |
| **Member 2** | Encoding & File Serialization | `bitstream.py` | Vector quantization, codebook I/O, binary bitstream packing/unpacking |
| **Member 3** | Decoding, Metrics & TA Interface | `main.py` | Image reconstruction, Compression Ratio, MSE, CLI/Menu |

*See [TASKS.md](file:///c:/Users/Youssef%20Ansary/Desktop/College/Info%20&%20Compression/Assignment%203/Vector-quantization/TASKS.md) for full technical details, formulas, and function specifications.*

---

## 🚀 How to Run (Instructions for TA)

### Requirements
Ensure Python 3.x and required dependencies are installed:
```bash
pip install numpy pillow
```

### 1. Compression
```bash
python main.py compress --image <path_to_image> --block_h <height> --block_w <width> --k <codebook_size> --codebook <codebook_out_path> --stream <binary_stream_out_path>
```
*Example:*
```bash
python main.py compress --image sample.png --block_h 2 --block_w 2 --k 4 --codebook codebook.txt --stream compressed.bin
```

### 2. Decompression
```bash
python main.py decompress --codebook <codebook_path> --stream <binary_stream_path> --output <reconstructed_image_path>
```
*Example:*
```bash
python main.py decompress --codebook codebook.txt --stream compressed.bin --output reconstructed.png
```

---

## 📊 Metrics Calculation

- **Compression Ratio (CR):**
  $$\text{CR} = \frac{\text{Original Image Size (bits)}}{\text{Total Compressed Size (bits)}} = \frac{H \times W \times 8}{(K \times h_b \times w_b \times 8) + (N_{\text{blocks}} \times \lceil \log_2 K \rceil)}$$
- **Mean Squared Error (MSE):**
  $$\text{MSE} = \frac{1}{H \times W} \sum_{i=1}^H \sum_{j=1}^W (I_{\text{original}}(i, j) - I_{\text{reconstructed}}(i, j))^2$$
