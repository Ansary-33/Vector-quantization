import os
import math
import numpy as np
from PIL import Image

import lbg
import bitstream


def reconstruct_image(indices, codebook, orig_h, orig_w, block_h, block_w):
    # the image was padded so it contains whole blocks only
    blocks_down = math.ceil(orig_h / block_h)
    blocks_across = math.ceil(orig_w / block_w)

    padded_image = np.zeros((blocks_down * block_h, blocks_across * block_w))

    for block_number in range(len(indices)):
        codeword = codebook[indices[block_number]]

        # where this block starts in the image (blocks are in row-major order)
        top = (block_number // blocks_across) * block_h
        left = (block_number % blocks_across) * block_w

        # copy the codeword values into the block
        for i in range(block_h):
            for j in range(block_w):
                padded_image[top + i][left + j] = codeword[i * block_w + j]

    # remove the padding
    return padded_image[:orig_h, :orig_w]


def calculate_mse(original, reconstructed):
    difference = original.astype(float) - reconstructed.astype(float)
    return np.sum(difference * difference) / difference.size


def calculate_compression_ratio(orig_h, orig_w, block_h, block_w, k, n_blocks):
    bits_per_index = bitstream.calculate_bits_per_index(k)

    original_size = orig_h * orig_w * 8
    codebook_size = k * block_h * block_w * 8
    labels_size = n_blocks * bits_per_index

    return original_size / (codebook_size + labels_size)


def compress():
    image_path = input("Image path: ")
    block_h = int(input("Block height: "))
    block_w = int(input("Block width: "))
    k = int(input("Codebook size K (power of 2: 2, 4, 8, ...): "))
    codebook_path = input("Codebook file to save (default: codebook.txt): ")
    stream_path = input("Binary file to save (default: compressed.bin): ")

    if codebook_path == "":
        codebook_path = "codebook.txt"

    if stream_path == "":
        stream_path = "compressed.bin"

    if k < 1 or (k & (k - 1)) != 0:
        print("K must be a power of 2.")
        return

    #pad the image, cut it into blocks, build the codebook
    padded_image, vectors, metadata = lbg.preprocess_image_pipeline(image_path, block_h, block_w)
    codebook = lbg.train_lbg_codebook(vectors, k)

    # the codebook file keeps whole numbers, so round it before encoding
    # (this way the encoder and the decoder use exactly the same codebook)
    new_codebook = []

    for codeword in codebook:
        new_codeword = []

        for value in codeword:
            new_codeword.append(bitstream.clean_value(value))

        new_codebook.append(new_codeword)

    codebook = new_codebook

    #label every block with its nearest codeword and save the files
    indices = bitstream.find_all_indices(vectors.tolist(), codebook)
    bits_per_index = bitstream.calculate_bits_per_index(k)
    bit_string = bitstream.indices_to_bits(indices, bits_per_index)
    byte_data, padding_count = bitstream.bits_to_bytes(bit_string)

    orig_h = metadata['orig_h']
    orig_w = metadata['orig_w']
    bitstream.save_codebook(codebook, block_h, block_w, codebook_path)
    bitstream.save_bin_file(stream_path, byte_data, orig_h, orig_w)

    # sizes
    n_blocks = len(indices)
    ratio = calculate_compression_ratio(orig_h, orig_w, block_h, block_w, k, n_blocks)
    file_bytes = os.path.getsize(codebook_path) + os.path.getsize(stream_path)

    print("\n--- Compression Statistics ---")
    print("Image size:", orig_h, "x", orig_w)
    print("Number of blocks:", n_blocks)
    print("Original size:", orig_h * orig_w * 8, "bits")
    print("Compressed size (codebook + labels):",
          k * block_h * block_w * 8 + n_blocks * bits_per_index, "bits")
    print("Compression ratio:", round(ratio, 2), ": 1")
    print("Actual files on disk (codebook + bin):", file_bytes * 8, "bits")
    print("Compression done.")


def decompress():
    codebook_path = input("Codebook file (default: codebook.txt): ")
    stream_path = input("Binary file (default: compressed.bin): ")
    output_path = input("Output image path (default: reconstructed.png): ")
    original_path = input("Original image to calculate MSE (press Enter to skip): ")

    if codebook_path == "":
        codebook_path = "codebook.txt"
    if stream_path == "":
        stream_path = "compressed.bin"
    if output_path == "":
        output_path = "reconstructed.png"
    

    #read the two files
    codebook, block_h, block_w = bitstream.load_codebook(codebook_path)
    orig_h, orig_w, byte_data = bitstream.load_bin_file(stream_path)

    k = len(codebook)
    n_blocks = bitstream.calculate_index_count(orig_h, orig_w, block_h, block_w)
    bits_per_index = bitstream.calculate_bits_per_index(k)
    indices = bitstream.bytes_to_indices(byte_data, bits_per_index, n_blocks)

    image = reconstruct_image(indices, codebook, orig_h, orig_w, block_h, block_w)
    Image.fromarray(image.astype(np.uint8)).save(output_path)

    print("\n--- Decompression ---")
    print("Reconstructed image saved to:", output_path)
    ratio = calculate_compression_ratio(orig_h, orig_w, block_h, block_w, k, n_blocks)
    print("Compression ratio:", round(ratio, 2), ": 1")

    if original_path != "":
        original = lbg.load_image(original_path)
        if original.shape != image.shape:
            print("The original image has a different size, cannot calculate MSE.")
        else:
            print("MSE:", round(calculate_mse(original, image), 3))


def main():
    while True:
        print("\n1. Compress")
        print("2. Decompress")
        print("3. Exit")
        choice = input("Choose: ")

        if choice == "1":
            compress()
        elif choice == "2":
            decompress()
        elif choice == "3":
            break
        else:
            print("Wrong choice.")


if __name__ == '__main__':
    main()
