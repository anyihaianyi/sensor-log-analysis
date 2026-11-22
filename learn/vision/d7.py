import numpy as np

def conv2d_naive(img, kernel):
    img = np.array(img, dtype="float32")
    kernel = np.array(kernel, dtype="float32")

    kh = kernel.shape[0]
    kw = kernel.shape[1]

    if img.ndim == 2:
        H = img.shape[0]
        W = img.shape[1]

        out_h = H - kh + 1
        out_w = W - kw + 1

        output = np.zeros((out_h, out_w), dtype="float32")

        for i in range(out_h):
            for j in range(out_w):
                output[i, j] = np.sum(img[i:i+kh, j:j+kw] * kernel)
        return output
    elif img.ndim == 3:
        H, W, C = img.shape
             
        out_h = H - kh + 1
        out_w = W - kw + 1
             
        output = np.zeros((out_h, out_w, C), dtype="float32")
        for c in range(C):     
            for i in range(out_h):
                for j in range(out_w):
                    output[i, j, c] = np.sum(img[i:i+kh, j:j+kw, c] * kernel)
        return output

A = np.array([[1,2,3,2,1],
              [2,4,6,4,2],
              [3,6,9,6,3],
              [2,4,6,4,2],
              [1,2,3,2,1]], dtype=np.float32)
kernel = np.ones((3,3), dtype=np.float32)
print(conv2d_naive(A, kernel))