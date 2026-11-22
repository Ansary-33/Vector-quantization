import numpy as np
import lbg

def test_lecture_example():
    print("=== Testing Lecture 8 Example (Slides 7-17) ===")
    
    # 6x6 test image from Slide 7
    raw_image = np.array([
        [1,  2,  7,  9,  4, 11],
        [3,  4,  6,  6, 12, 12],
        [4,  9, 15, 14,  9,  9],
        [10, 10, 20, 18,  8,  8],
        [4,  3, 17, 16,  1,  4],
        [4,  5, 18, 18,  5,  6]
    ], dtype=np.uint8)

    # 1. Padding check
    padded, meta = lbg.pad_image(raw_image, block_h=2, block_w=2)
    assert meta['orig_h'] == 6 and meta['orig_w'] == 6
    assert meta['pad_bottom'] == 0 and meta['pad_right'] == 0
    print("[PASS] Padding check for 6x6 image.")

    # 2. Vectorization check
    vectors = lbg.image_to_vectors(padded, block_h=2, block_w=2)
    assert vectors.shape == (9, 4), f"Expected shape (9, 4), got {vectors.shape}"
    print("[PASS] Vectorization: 9 blocks of dimension 4.")

    # 3. Round-trip image reconstruction check
    reconstructed_raw = lbg.vectors_to_image(vectors, 6, 6, 2, 2)
    np.testing.assert_array_equal(padded, reconstructed_raw)
    print("[PASS] Vectors to image round-trip is exact.")

    # 4. Check initial centroid (Slide 8-11)
    c0 = np.mean(vectors, axis=0)
    expected_c0 = np.array([62/9, 77/9, 86/9, 87/9])
    np.testing.assert_allclose(c0, expected_c0, atol=1e-5)
    print(f"[PASS] Initial centroid: {np.round(c0, 1)} matches slide 11: [6.9, 8.5, 9.5, 9.7]")

    # 5. Check splitting to 2 vectors (Slide 12)
    y, z = lbg.split_vector(c0)
    np.testing.assert_array_equal(y, [6, 8, 9, 9])
    np.testing.assert_array_equal(z, [7, 9, 10, 10])
    print(f"[PASS] First split: Y={y.astype(int)}, Z={z.astype(int)} matches slide 12.")

    # 6. Check nearest centroid assignments (Slide 13-14)
    cb_2 = np.array([y, z])
    # Lecture uses Manhattan distance in Slide 13: |x - y|
    assignments_manhattan = lbg.find_nearest_centroids(vectors, cb_2, metric='manhattan')
    # Slide 14: Left has 5 vectors (0, 1, 5, 6, 8), Right has 4 vectors (2, 3, 4, 7)
    assert np.sum(assignments_manhattan == 0) == 5
    assert np.sum(assignments_manhattan == 1) == 4
    print("[PASS] Split 1 assignments: Cluster 0 has 5 blocks, Cluster 1 has 4 blocks.")

    # 7. Check full LBG training to K=4
    final_cb = lbg.train_lbg_codebook(vectors, k=4, metric='manhattan')
    print("Final Codebook (Manhattan):")
    print(np.round(final_cb, 2))

    # Also test with Euclidean metric
    final_cb_euc = lbg.train_lbg_codebook(vectors, k=4, metric='euclidean')
    print("Final Codebook (Euclidean):")
    print(np.round(final_cb_euc, 2))

    # Expected codebook from Slide 17:
    # V0: [2, 3, 4, 5]
    # V1: [8, 9, 7, 7]
    # V2: [4, 10, 11, 11]
    # V3: [16, 15, 19, 18]
    expected_slide17 = np.array([
        [2, 3, 4, 5],
        [8, 9, 7, 7],
        [4, 10, 11, 11],
        [16, 15, 19, 18]
    ], dtype=float)

    # Let's match each centroid to the closest expected centroid
    matched = 0
    for vec in final_cb:
        for exp in expected_slide17:
            if np.allclose(vec, exp, atol=1e-1):
                matched += 1
                break
    assert matched == 4, f"Expected 4 exact matching vectors from slide 17, matched {matched}"
    print("[SUCCESS] All 4 final codebook vectors match Slide 17 exactly!")


def test_padding_arbitrary_sizes():
    print("\n=== Testing Arbitrary Image Padding ===")
    img = np.random.randint(0, 256, (25, 37), dtype=np.uint8)
    padded, meta = lbg.pad_image(img, block_h=4, block_w=4)
    assert padded.shape == (28, 40)
    assert meta['orig_h'] == 25 and meta['orig_w'] == 37
    assert meta['pad_h'] == 28 and meta['pad_w'] == 40
    
    vecs = lbg.image_to_vectors(padded, block_h=4, block_w=4)
    assert vecs.shape == ((28 // 4) * (40 // 4), 16)
    
    unpadded = lbg.unpad_image(padded, meta['orig_h'], meta['orig_w'])
    np.testing.assert_array_equal(img, unpadded)
    print("[PASS] Arbitrary dimension padding and unpadding working cleanly.")


if __name__ == '__main__':
    test_lecture_example()
    test_padding_arbitrary_sizes()
    print("\nALL MEMBER 1 TESTS PASSED SUCCESSFULLY!")
