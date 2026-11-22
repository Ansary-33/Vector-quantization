import numpy as np
import lbg


def test_lecture_example():
    raw_image = np.array([
        [1,  2,  7,  9,  4, 11],
        [3,  4,  6,  6, 12, 12],
        [4,  9, 15, 14,  9,  9],
        [10, 10, 20, 18,  8,  8],
        [4,  3, 17, 16,  1,  4],
        [4,  5, 18, 18,  5,  6]
    ], dtype=np.uint8)

    padded, meta = lbg.pad_image(raw_image, block_h=2, block_w=2)
    vectors = lbg.image_to_vectors(padded, block_h=2, block_w=2)
    assert vectors.shape == (9, 4)

    reconstructed_raw = lbg.vectors_to_image(vectors, 6, 6, 2, 2)
    np.testing.assert_array_equal(padded, reconstructed_raw)

    c0 = np.mean(vectors, axis=0)
    expected_c0 = np.array([62/9, 77/9, 86/9, 87/9])
    np.testing.assert_allclose(c0, expected_c0, atol=1e-5)

    y, z = lbg.split_vector(c0)
    np.testing.assert_array_equal(y, [6, 8, 9, 9])
    np.testing.assert_array_equal(z, [7, 9, 10, 10])

    cb_2 = np.array([y, z])
    assignments = lbg.find_nearest_centroids(vectors, cb_2, metric='manhattan')
    assert np.sum(assignments == 0) == 5
    assert np.sum(assignments == 1) == 4

    final_cb = lbg.train_lbg_codebook(vectors, k=4, metric='manhattan')
    expected_cb = np.array([
        [2, 3, 4, 5],
        [8, 9, 7, 7],
        [4, 10, 11, 11],
        [16, 15, 19, 18]
    ], dtype=float)

    matched = 0
    for vec in final_cb:
        for exp in expected_cb:
            if np.allclose(vec, exp, atol=1e-1):
                matched += 1
                break
    assert matched == 4
    print("Test lecture example passed.")


def test_padding():
    img = np.random.randint(0, 256, (25, 37), dtype=np.uint8)
    padded, meta = lbg.pad_image(img, block_h=4, block_w=4)
    assert padded.shape == (28, 40)
    
    vecs = lbg.image_to_vectors(padded, block_h=4, block_w=4)
    assert vecs.shape == ((28 // 4) * (40 // 4), 16)
    
    unpadded = lbg.unpad_image(padded, meta['orig_h'], meta['orig_w'])
    np.testing.assert_array_equal(img, unpadded)
    print("Test padding passed.")


if __name__ == '__main__':
    test_lecture_example()
    test_padding()
    print("All tests passed.")
