import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

logo = cv.imread("cse-logo.png", cv.IMREAD_GRAYSCALE)
assert logo is not None, "Failed to read logo file."

def remove_bg(img, thresh, tol):
    return np.where(np.abs(img.astype(np.int32) - thresh) <= tol, 0, 1).astype(np.uint8)

def img_hist(img, buckets=256, L=None):
    if L is None:
        L = np.append(np.linspace(np.min(img), np.max(img), buckets), np.max(img) + 1)
    
    return np.array([np.sum((img >= L[i]) & (img < L[i+1])) for i in range(len(L) - 1)])

# plt.bar(range(256), img_hist(logo, L=np.array(range(257))), color='blue', edgecolor='black', alpha=0.7)
# plt.xlabel('Value')
# plt.ylabel('Frequency')
# plt.title('Image Histogram')
# plt.show()

mask = remove_bg(logo, 255, 55)
# mask = remove_bg(logo, 227, 28)

red_background = np.zeros((logo.shape[0], logo.shape[1], 3), dtype=np.uint8)
red_background[...] = [0, 0, 255] 

new_logo = np.where(mask[...,None] == 1, cv.cvtColor(logo, cv.COLOR_GRAY2BGR), red_background)

cv.imshow('New Logo with Red Background', new_logo)
# cv.imwrite('red_bg_cse-logo.png', new_logo)
cv.waitKey(0)

def resize_nn(img, factor):
    ret = np.zeros((int(img.shape[0] * factor), int(img.shape[1] * factor)))
    for i in range(ret.shape[0]):
        for j in range(ret.shape[1]):
            ret[i, j] = img[int(i / factor), int(j / factor)]
    return ret.astype(np.uint8)

def resize_bl(img, factor):
    ret = np.zeros((int(img.shape[0] * factor), int(img.shape[1] * factor)))
    for i in range(ret.shape[0]):
        for j in range(ret.shape[1]):
            x = i / factor
            y = j / factor
            x0 = int(i / factor)
            y0 = int(j / factor)
            x1 = min(img.shape[0]-1, x0+1)
            y1 = min(img.shape[1]-1, y0+1)

            M = np.array([(x1-x)*(y1-y), (x1-x)*(y-y0), (x-x0)*(y1-y), (x-x0)*(y-y0)])
            Q = np.array([img[x0, y0], img[x0, y1], img[x1, y0], img[x1, y1]])
            ret[i, j] = int(np.dot(M, Q))
    return ret.astype(np.uint8)

dog = cv.imread('the_dog.png', cv.IMREAD_COLOR)
assert dog is not None, "Failed to read dog file."

f = (max(dog.shape) * 0.25) / 100 

resized_logo_nn = resize_nn(logo, f)
resized_logo_bl = resize_bl(logo, f)
resized_mask_nn = resize_nn(mask, f)
resized_mask_bl = resize_bl(mask, f)

horiz_logo = np.concatenate((resized_logo_nn, resized_logo_bl), axis=1)
horiz_mask = np.concatenate((resized_mask_nn * 255, resized_mask_bl * 255), axis=1)
four_by_four = np.concatenate((horiz_logo, horiz_mask), axis=0)
cv.imshow('Resized image and mask', four_by_four)
# cv.imwrite('resized_images.png', four_by_four)
cv.waitKey(0)

def merge(fg, mask, bg):
    ret = np.zeros((bg.shape[0], bg.shape[1], 3))
    x_offset = bg.shape[0] - fg.shape[0]
    y_offset = 0
    for i in range(bg.shape[0]):
        for j in range(bg.shape[1]):
            x = i - x_offset
            y = j - y_offset

            ret[i, j] = bg[i, j]
            if (0<=x<=fg.shape[0]-1 and 0<=y<=fg.shape[1]-1): 
                for k in range(3): ret[i, j, k] = mask[x, y] * fg[x, y] + (1 - mask[x, y]) * bg[i, j, k]

    return ret.astype(np.uint8)

merged_img = merge(resized_logo_nn, resized_mask_nn, dog)
merged_img = np.mean(merged_img,axis=2).astype(np.uint8)
cv.imshow('Final image', merged_img)
# cv.imwrite('dog_logo.png', merged_img)
cv.waitKey(0)

hdr_img = cv.imread('memorial.hdr', cv.IMREAD_ANYDEPTH)
hdr_gray = np.mean(hdr_img, axis=2)

def img_analysis(img):
    max_intensity = np.max(img)
    min_intensity = np.min(img)
    contrast_ratio = max_intensity / min_intensity

    print("Max Intensity:", max_intensity)
    print("Min Intensity:", min_intensity)
    print("Contrast Ratio:", contrast_ratio)
    return min_intensity, max_intensity, contrast_ratio

min_i, max_i, contrast = img_analysis(hdr_gray)

def linear_scale(img, r, s=255):
    # ret = np.zeros((img.shape[0], img.shape[1]))
    # for i in range(ret.shape[0]):
    #     for j in range(ret.shape[1]):
    #         ret[i, j] = max(0, min(255, img[i, j] * s / r))
    # return ret.astype(np.uint8)
    return np.clip(img * s / r, 0, 255).astype(np.uint8)
    

clip_max = linear_scale(hdr_gray, max_i)
clip_min = linear_scale(hdr_gray, min_i, 1)

both_clips = np.concatenate((clip_max, clip_min), axis=1)
cv.imshow('Linearly scaled HDR', both_clips)
# cv.imwrite('linear_HDRs.png', both_clips)
cv.waitKey(0)

log_image = (255 / np.log(contrast) * np.log(hdr_gray / min_i)).astype(np.uint8)
cv.imshow('Logarithmic image', log_image)
# cv.imwrite('logarithmic_HDR.png', log_image)
cv.waitKey(0)

gamma_image = (np.exp(np.log(255) / np.log(contrast) * np.log(hdr_gray / min_i))).astype(np.uint8)
cv.imshow('Gamma image', gamma_image)
# cv.imwrite('gamma_HDR.png', gamma_image)
cv.waitKey(0)

plt.bar(range(256), img_hist(np.log(hdr_gray)), color='blue', edgecolor='black', alpha=0.7)
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Logarithmic HDR Image Histogram')
plt.show()

def hist_eq(img, min=0, max=255):
    hist = img_hist(img)
    D = np.zeros(len(hist))
    for i in range(len(hist)):
        D[i] = D[i-1] if i > 0 else 0
        D[i] += min + (max) * hist[i] / img.size
    D = np.round(D).astype(np.uint8)

    min_v = np.min(img)
    max_v = np.max(img)

    return D, D[np.floor(255 * (img-min_v) / (max_v - min_v)).astype(np.uint8)]

_, eq_hdr = hist_eq(np.log(hdr_gray))
cv.imshow('Histogram Equalized HDR', eq_hdr)
# cv.imwrite('equalized_HDR.png', eq_hdr)

plt.bar(range(256), img_hist(eq_hdr), color='blue', edgecolor='black', alpha=0.7)
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Equalized Image Histogram')
plt.show()
cv.waitKey(0)

def hist_match(src, dst):
    _, src_eq = hist_eq(src)
    Tz, _ = hist_eq(dst)
    D = np.zeros(len(Tz), dtype=np.uint8)
    for i in range(len(Tz)):
        low = 0
        high = len(Tz)-1
        while (low < high):
            mid = (low + high) >> 1
            if Tz[mid] == i: 
                D[i] = mid
                break
            if Tz[mid] > i: high = mid-1
            else: low = mid+1
        D[i] = low

    return D[src_eq]

my_img = cv.imread('landscape.png', cv.IMREAD_GRAYSCALE).astype(np.uint8)
match_img = hist_match(np.log(hdr_gray), my_img)

cv.imshow('Target Image', my_img)
plt.bar(range(256), img_hist(my_img), color='blue', edgecolor='black', alpha=0.7)
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Target Image Histogram')
plt.show()
cv.waitKey(0)

matches = np.concatenate((match_img, my_img), axis=1)
cv.imshow('Histogram Matched Image', matches)
# cv.imwrite('matched_HDR.png', match_img)

plt.bar(range(256), img_hist(match_img), color='blue', edgecolor='black', alpha=0.7)
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Matched Image Histogram')
plt.show()
cv.waitKey(0)

def apply_kernel(img, kern):
    if len(kern.shape) == 1: kern = kern.reshape(-1, 1)
    if len(img.shape) == 1: img = img.reshape(-1, 1)
    assert len(kern.shape) == 2

    a = (kern.shape[0] - 1) // 2
    b = (kern.shape[1] - 1) // 2

    ret = np.zeros(np.multiply(2, (a, b)) + img.shape)
    for i in range(ret.shape[0]):
        for j in range(ret.shape[1]):
            for s in range(2*a+1):
                for t in range(2*b+1):
                    x = i-s
                    y = j-t
                    if (0 <= x < img.shape[0] and 0 <= y < img.shape[1]): ret[i, j] += kern[s, t] * img[x, y]

    return ret

def gamma_image(img, a):
    min_img = np.min(img)
    max_img = np.max(img)

    return max_img * ((img - min_img) / (max_img - min_img)) ** a

def exp_image(img, s=255):
    min_img = np.min(img)
    max_img = np.max(img)

    return np.power(s, ((img - min_img) / (max_img - min_img)))

hdr_img = cv.imread('memorial.hdr', cv.IMREAD_ANYDEPTH)
hdr_gray = np.mean(hdr_img, axis=2)
log_hdr = np.log(hdr_gray).astype(np.float64)

def get_gaussian_kernel(sigma):
    a = b = int(np.ceil(3 * sigma))
    kern_h = np.zeros((1, 2*a+1)) 
    kern_v = np.zeros(2*b+1)

    sum_k = 0

    f = 1 / (2 * sigma * sigma)

    for s in range(-a, a+1):
        val = np.exp(-s * s * f)
        sum_k += val
        kern_h[0, a+s] = val
        kern_v[b+s] = val

    K = np.sum(kern_h) ** 2
    kern_h /= K

    return kern_h, kern_v

gauss_h1, gauss_v1 = get_gaussian_kernel(3)
gauss_h2, gauss_v2 = get_gaussian_kernel(1)
# print(np.all(apply_kernel(gauss_h, gauss_v) == apply_kernel(gauss_v, gauss_h)))

smooth_img1 = exp_image(apply_kernel(apply_kernel(log_hdr, gauss_h1), gauss_v1)).astype(np.uint8)[9:-9,9:-9]

cv.imshow('Gaussian image, sigma = 3', smooth_img1)
# cv.imwrite('gauss_3.png', smooth_img1)
cv.waitKey(0)

smooth_img2 = exp_image(apply_kernel(apply_kernel(log_hdr, gauss_h2), gauss_v2)).astype(np.uint8)[3:-3,3:-3]

cv.imshow('Gaussian image, sigma = 1', smooth_img2)
# cv.imwrite('gauss_1.png', smooth_img2)
cv.waitKey(0)

gauss_h, gauss_v = get_gaussian_kernel(3)

def scale(img, s=255, shift=None):
    if shift is None: shift = np.min(img)
    max_img = np.max(img)
    return ((img - shift) / (max_img - shift) * s)

test = scale(log_hdr)

l = (gauss_v.shape[0] - 1) // 2
low_image = apply_kernel(apply_kernel(test, gauss_h), gauss_v)[l:-l,l:-l]
high_image = np.clip(test - low_image, 0, 255)
reduced_low_image = gamma_image(low_image, 0.2)

im1 = test.astype(np.uint8)
im2 = low_image.astype(np.uint8)
im3 = high_image.astype(np.uint8)
im4 = reduced_low_image.astype(np.uint8)
im5 = scale(reduced_low_image + high_image).astype(np.uint8)
im6 = exp_image(reduced_low_image + high_image).astype(np.uint8)

cv.imshow('Log-image', im1)
# cv.imwrite('logarithmic_HDR_2.png', im1)
cv.waitKey(0)
cv.imshow('Low Freq Log-image', im2)
# cv.imwrite('gamma_gauss_low.png', im2)
cv.waitKey(0)
cv.imshow('High Freq Log-image', im3)
# cv.imwrite('gamma_gauss_high.png', im3)
cv.waitKey(0)
cv.imshow('Gamma Reduced Low Freq Log-image', im4)
# cv.imwrite('gamma_gauss_low_reduced.png', im4)
cv.waitKey(0)
cv.imshow('Reduced Log-image, gamma', im5)
# cv.imwrite('gamma_gauss_reduced.png', im5)
cv.waitKey(0)
cv.imshow('Reduced image, gamma', im6)
# cv.imwrite('final_gauss_reduced.png', im6)
cv.waitKey(0)

def bilateral_filter(img, sigS, sigR):
    gaussian = get_gaussian_kernel(sigS)[1]
    a = (gaussian.shape[0] - 1) // 2
    ret = np.zeros(np.multiply(2, (a, a)) + img.shape)

    f = -1 / (2 * sigR * sigR)

    for i in range(ret.shape[0]):
        for j in range(ret.shape[1]):
            x = i-a
            y = j-a
            Wp = 0

            try: Ip = img[x, y]
            except: Ip = 0

            for s in range(2*a+1):
                for t in range(2*a+1):
                    x_ = i-s
                    y_ = j-t
                    
                    try: Iq = img[x_, y_]
                    except: Iq = 0
                    
                    delI = Ip - Iq
                    w = gaussian[s]*gaussian[t]*np.exp(delI*delI*f)
                    Wp += w
                    ret[i,j] += w * Iq

            ret[i,j] /= Wp
        print(i / ret.shape[0] * 100)
    
    return ret[a:-a,a:-a]

log_bilateral_img = bilateral_filter(scale(log_hdr), 3, 15)
bilateral_img = exp_image(log_bilateral_img).astype(np.uint8)
cv.imshow('Log-Image filtered with parameters (3, 10)', log_bilateral_img.astype(np.uint8))
# cv.imwrite('bilateral_log_HDR.png', log_bilateral_img.astype(np.uint8))
cv.waitKey(0)

cv.imshow('Image filtered with parameters (3, 15)', bilateral_img)
# cv.imwrite('bilateral_HDR.png', bilateral_img)
cv.waitKey(0)

low_image = bilateral_filter(test, 2, 20)
high_image = np.clip(test - low_image, 0, 255)
reduced_low_image = gamma_image(low_image, 0.2)

im1 = test.astype(np.uint8)
im2 = low_image.astype(np.uint8)
im3 = high_image.astype(np.uint8)
im4 = reduced_low_image.astype(np.uint8)
im5 = scale(reduced_low_image + high_image).astype(np.uint8)
im6 = exp_image(reduced_low_image + high_image).astype(np.uint8)

cv.imshow('Log-image', im1)
# cv.imwrite('logarithmic_HDR_2.png', im1)
cv.waitKey(0)
cv.imshow('Low Freq Log-image', im2)
# cv.imwrite('gamma_bilateral_low.png', im2)
cv.waitKey(0)
cv.imshow('High Freq Log-image', im3)
# cv.imwrite('gamma_bilateral_high.png', im3)
cv.waitKey(0)
cv.imshow('Gamma Reduced Low Freq Log-image, gamma', im4)
# cv.imwrite('gamma_bilateral_low_reduced.png', im4)
cv.waitKey(0)
cv.imshow('Gamma Reduced Log-image', im5)
# cv.imwrite('gamma_bilateral_reduced.png', im5)
cv.waitKey(0)
cv.imshow('Gamma Reduced image', im6)
# cv.imwrite('final_bilateral_reduced.png', im6)
cv.waitKey(0)

def rgb_to_hsi(rgb_img):
    with np.errstate(divide='ignore', invalid='ignore'):
        rgb_img = rgb_img / 255

        R, G, B = rgb_img[:,:,2], rgb_img[:,:,1], rgb_img[:,:,0]

        I = np.mean(rgb_img, axis=2).astype(np.float64)

        min_RGB = np.min(rgb_img, axis=2)
        S = 1 - min_RGB / (I + 1e-10)

        num = 0.5 * ((R - G) + (R - B))
        denom = np.sqrt((R - G) ** 2 + (R - B) * (G - B))
        denom[denom == 0] = 1e-10
        theta = np.arccos(num / denom)
        
        H = np.zeros_like(I)
        H[B > G] = 2 * np.pi - theta[B > G]
        H[B <= G] = theta[B <= G]
        H = H / (2 * np.pi)

        return H, S, I

def hsi_to_rgb(H, S, I):
    H = H * 2 * np.pi  
    R = np.zeros_like(H)
    G = np.zeros_like(H)
    B = np.zeros_like(H)

    idx1 = (0 <= H) & (H < 2 * np.pi / 3)
    idx2 = (2 * np.pi / 3 <= H) & (H < 4 * np.pi / 3)
    idx3 = (4 * np.pi / 3 <= H) & (H < 2 * np.pi)
    H %= 2 * np.pi / 3

    B[idx1] = I[idx1] * (1 - S[idx1])
    R[idx1] = I[idx1] * (1 + S[idx1] * np.cos(H[idx1]) / np.cos(np.pi / 3 - H[idx1]))
    G[idx1] = 3 * I[idx1] - (R[idx1] + B[idx1])

    R[idx2] = I[idx2] * (1 - S[idx2])
    G[idx2] = I[idx2] * (1 + S[idx2] * np.cos(H[idx2]) / np.cos(np.pi / 3 - H[idx2]))
    B[idx2] = 3 * I[idx2] - (R[idx2] + G[idx2])
    
    G[idx3] = I[idx3] * (1 - S[idx3])
    B[idx3] = I[idx3] * (1 + S[idx3] * np.cos(H[idx3]) / np.cos(np.pi / 3 - H[idx3]))
    R[idx3] = 3 * I[idx3] - (G[idx3] + B[idx3])

    R = np.clip(R, 0, 1)
    G = np.clip(G, 0, 1)
    B = np.clip(B, 0, 1)

    rgb_img = np.stack([B, G, R], axis=-1)
    return rgb_img * 255

hdr_image = cv.imread('memorial.hdr', cv.IMREAD_ANYDEPTH)
hdr_image = hdr_image * 255 / np.max(hdr_image)

H, S, I = rgb_to_hsi(hdr_image)

def reduce_contrast(img, gamma=0.2):
    log_img = np.log(img + 1e-10).astype(np.float64)
    low_image = bilateral_filter(log_img, 2, 20)
    high_image = (scale(log_img) - low_image).astype(np.float64)
    reduced_low_image = gamma_image(low_image, gamma)
    return exp_image(reduced_low_image + high_image)

I_gamma_corrected = reduce_contrast(I, 0.5)
hsi_gamma_corrected_rgb = hsi_to_rgb(H, S, I_gamma_corrected / 255)

cv.imshow('Gamma-reduced intensity (RGB)', hsi_gamma_corrected_rgb.astype(np.uint8))
# cv.imwrite('contrast_reduction_I.png', hsi_gamma_corrected_rgb.astype(np.uint8))

gamma = 0.5

R_max = np.max(hdr_image[:,:,2])
G_max = np.max(hdr_image[:,:,1])
B_max = np.max(hdr_image[:,:,0])

# hist_img = hdr_image[:,:,1]
# plt.bar(np.linspace(np.min(hist_img), np.max(hist_img), 256), img_hist(hist_img), color='blue', edgecolor='black', alpha=0.7)
# plt.xlabel('Value')
# plt.ylabel('Frequency')
# plt.title('A graph')
# plt.show()

R_gamma_corrected = reduce_contrast(hdr_image[:,:,2], gamma) * R_max / 255
rgb_gamma_R_corrected = hdr_image.copy()
rgb_gamma_R_corrected[:,:,2] = R_gamma_corrected
# cv.imwrite('contrast_reduction_R.png', rgb_gamma_R_corrected.astype(np.uint8))

G_gamma_corrected = reduce_contrast(hdr_image[:,:,1], gamma) * G_max / 255
rgb_gamma_G_corrected = hdr_image.copy()
rgb_gamma_G_corrected[:,:,1] = G_gamma_corrected
# cv.imwrite('contrast_reduction_G.png', rgb_gamma_G_corrected.astype(np.uint8))

B_gamma_corrected = reduce_contrast(hdr_image[:,:,0], gamma) * B_max / 255
rgb_gamma_B_corrected = hdr_image.copy()
rgb_gamma_B_corrected[:,:,0] = B_gamma_corrected
# cv.imwrite('contrast_reduction_B.png', rgb_gamma_B_corrected.astype(np.uint8))

rgb_gamma_corrected = np.stack([B_gamma_corrected, G_gamma_corrected, R_gamma_corrected], axis=-1)
cv.imshow("RGB-reduced Image (RGB)", rgb_gamma_corrected.astype(np.uint8))
# cv.imwrite('contrast_reduction_RGB.png', rgb_gamma_corrected.astype(np.uint8))

# hist_img = G_gamma_corrected
# plt.bar(np.linspace(np.min(hist_img), np.max(hist_img), 256), img_hist(hist_img), color='blue', edgecolor='black', alpha=0.7)
# plt.xlabel('Value')
# plt.ylabel('Frequency')
# plt.title('A graph')
# plt.show()

final_I_gamma_corrected = 255 * np.power(hsi_gamma_corrected_rgb / 255, 1 / 2.2)
final_rgb_gamma_corrected = 255 * np.power(rgb_gamma_corrected / 255, 1 / 2.2)

cv.imshow("Gamma-reduced Intensity (sRGB)", final_I_gamma_corrected.astype(np.uint8))
cv.imshow("RGB-reduced Image (sRGB)", final_rgb_gamma_corrected.astype(np.uint8))
cv.imwrite('final_contrast_reduction_I.png', final_I_gamma_corrected.astype(np.uint8))
cv.imwrite('final_contrast_reduction_RGB.png', final_rgb_gamma_corrected.astype(np.uint8))

cv.waitKey(0)
cv.destroyAllWindows()