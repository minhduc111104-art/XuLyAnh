import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def print_info(img, title=""):
    h, w = img.shape[:2]
    c = img.shape[2] if len(img.shape) > 2 else 1
    print(f"--- {title} ---")
    print(f"Kích thước: {w}x{h}, Số kênh màu: {c}")

def show_menu():
    print("\n" + "="*50)
    print("MENU XỬ LÝ ẢNH VỚI PYTHON & OPENCV")
    print("1. Đọc ảnh & Hiện thông tin")
    print("2. Đọc ảnh xám trực tiếp & Thông tin")
    print("3. Chuyển ảnh xám sang Đen Trắng (Binary)")
    print("4. Ghi ảnh ra file")
    print("5. Tách kênh màu & Hiển thị")
    print("6. Histogram ảnh xám")
    print("7. Histogram ảnh màu (3 kênh)")
    print("8. Cân bằng lược đồ xám (Histogram Equalization)")
    print("9. Thay đổi kích thước theo tỷ lệ %")
    print("10. Resize theo kích thước nhập từ bàn phím")
    print("11. Cắt ảnh thành 4 phần (Hàng ngang)")
    print("12. Đảo màu ảnh xám")
    print("13. Tăng/Giảm độ sáng")
    print("14. Khử nhiễu Gaussian")
    print("15. Khử nhiễu Trung vị (Median)")
    print("16. Khử nhiễu Trung bình (Blur)")
    print("17. Biên ảnh Prewitt")
    print("18. Biên ảnh Sobel")
    print("19. Biên ảnh Laplacian")
    print("20. Tịnh tiến ảnh")
    print("21. Quay ảnh")
    print("22. Đối xứng ảnh (Flip)")
    print("23. Nghiêng ảnh (Shear)")
    print("0. Thoát")
    print("="*50)

path = 'datasets/lena.jpg'#dự phòng: tao.jpg

while True:
    show_menu()
    choice = input("Chọn chức năng (0-23): ")
    
    if choice == '0': break

    # Tiền kiểm tra file
    if not os.path.exists(path):
        print("Lỗi: Không tìm thấy file datasets/tao.jpg")
        continue

    img = cv2.imread(path)

    if choice == '1':
        cv2.imshow("Anh Goc", img)
        print_info(img, "Ảnh gốc")
        cv2.waitKey(0)

    elif choice == '2':
        gray_direct = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        cv2.imshow("Anh Xam Truc Tiep", gray_direct)
        print_info(gray_direct, "Ảnh xám")
        cv2.waitKey(0)

    elif choice == '3':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        cv2.imshow("Binary Image", binary)
        cv2.waitKey(0)

    elif choice == '4':
        if cv2.imwrite('datasets/lena_save.jpg', img):
            print("Đã ghi file thành công!")
        else:
            print("Lỗi khi ghi file.")

    elif choice == '5':
        b, g, r = cv2.split(img)
        titles = ['Original', 'Blue', 'Green', 'Red']
        images = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB), b, g, r]
        for i in range(4):
            plt.subplot(1, 4, i+1), plt.imshow(images[i], 'gray' if i>0 else None)
            plt.title(titles[i])
        plt.show()

    elif choice == '6':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        plt.figure(figsize=(10, 5))
        plt.subplot(121), plt.imshow(gray, cmap='gray'), plt.title('Gray Image')
        plt.subplot(122), plt.hist(gray.ravel(), 256, [0, 256]), plt.title('Histogram')
        plt.show()

    elif choice == '7':
        color = ('b', 'g', 'r')
        plt.figure()
        for i, col in enumerate(color):
            histr = cv2.calcHist([img], [i], None, [256], [0, 256])
            plt.plot(histr, color=col)
        plt.title('Color Histogram')
        plt.show()

    elif choice == '8':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        equ = cv2.equalizeHist(gray)
        res = np.hstack((gray, equ)) # Ghép 2 ảnh cạnh nhau
        cv2.imshow('Ảnh xám gốc và ảnh sau cân bằng', res)
        cv2.waitKey(0)

    elif choice == '9':
        scale_percent = float(input("Nhập tỉ lệ % muốn resize (vd: 50): "))
        width = int(img.shape[1] * scale_percent / 100)
        height = int(img.shape[0] * scale_percent / 100)
        img_res_p = cv2.resize(img, (width, height))
        cv2.imshow("9. Resize %", img_res_p)
        cv2.waitKey(0)

    elif choice == '10':
        w = int(input("Nhập width: "))
        h = int(input("Nhập height: "))
        resized = cv2.resize(img, (w, h))
        cv2.imshow("Custom Resize", resized)
        cv2.waitKey(0)

    elif choice == '11':
        h, w = img.shape[:2]
        mid_h, mid_w = h // 2, w // 2
        p1 = img[0:mid_h, 0:mid_w]
        p2 = img[0:mid_h, mid_w:w]
        p3 = img[mid_h:h, 0:mid_w]
        p4 = img[mid_h:h, mid_w:w]
        titles = ['Part 1', 'Part 2', 'Part 3', 'Part 4']
        parts = [p1, p2, p3, p4]
        for i in range(4):
            plt.subplot(1, 4, i+1), plt.imshow(cv2.cvtColor(parts[i], cv2.COLOR_BGR2RGB))
            plt.title(titles[i]), plt.axis('off')
        plt.show()

    elif choice == '12':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        inverted = 255 - gray
        cv2.imshow("Inverted Gray", inverted)
        cv2.waitKey(0)

    elif choice == '13':
        val = int(input("Nhập độ sáng cộng thêm (-255 đến 255): "))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        #chuyển sang hệ màu HSV:
        #H (Hue - Tông màu)     S(Saturation - Độ bão hòa)  V (Value - Giá trị độ sáng)
        h, s, v = cv2.split(hsv)
        v = cv2.add(v, val)# tăng/giảm độ sáng 1 lượng là val
        #add đã tự động xử lý v ra ngoài ngưỡng [0..255]
        #Nếu kết quả > 255, nó sẽ giữ chặt ở mức 255.
        #Nếu kết quả < 0, nó sẽ giữ chặt ở mức 0.
        final_hsv = cv2.merge((h, s, v)) #trộn 3 kênh màu thành 1 ảnh
        bright_img = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR) # chuyển ngược HSV về BGR
        cv2.imshow("Brightness", bright_img)
        cv2.waitKey(0)
        #Cách 2: coi ảnh là mảng 3 chiều và dùng vòng lặp + if để xử lý
        # Lấy thông tin kích thước ảnh
        # height, width, channels = img.shape
        # Tạo một bản sao để tránh làm hỏng ảnh gốc
        # bright_img = img.copy()
        # Duyệt mảng 3 chiều 
        # for i in range(height):       # Duyệt theo dòng
        #     for j in range(width):    # Duyệt theo cột
        #         for c in range(channels): # Duyệt qua 3 kênh màu (0:B, 1:G, 2:R)
        #             # Tính toán giá trị mới
        #             new_val = int(img[i, j, c]) + val
        #             # Xử lý vượt ngưỡng (Clipping)
        #             if new_val > 255:
        #                 new_val = 255
        #             elif new_val < 0:
        #                 new_val = 0
        #             bright_img[i, j, c] = new_val

    elif choice == '14':
        blur = cv2.GaussianBlur(img, (5, 5), 0)
        cv2.imshow("Gaussian Blur", blur)
        cv2.waitKey(0)

    elif choice == '15':
        median = cv2.medianBlur(img, 5)
        cv2.imshow("Median Blur", median)
        cv2.waitKey(0)

    elif choice == '16':
        avg_blur = cv2.blur(img, (5, 5))
        cv2.imshow("Average Blur", avg_blur)
        cv2.waitKey(0)

    elif choice == '17':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kernelx = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
        kernely = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        prewittx = cv2.filter2D(gray, -1, kernelx)
        prewitty = cv2.filter2D(gray, -1, kernely)
        cv2.imshow("Prewitt", prewittx + prewitty)
        cv2.waitKey(0)

    elif choice == '18':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        cv2.imshow("Sobel", np.uint8(np.absolute(sobelx) + np.absolute(sobely)))
        cv2.waitKey(0)

    elif choice == '19':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        cv2.imshow("Laplacian", np.uint8(np.absolute(laplacian)))
        cv2.waitKey(0)

    elif choice == '20':
        tx = int(input("Nhập tịnh tiến x: "))
        ty = int(input("Nhập tịnh tiến y: "))
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        dst = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
        cv2.imshow("Translation", dst)
        cv2.waitKey(0)

    elif choice == '21':
        angle = float(input("Nhập góc quay (độ): "))
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h))
        cv2.imshow("Rotated", rotated)
        cv2.waitKey(0)

    elif choice == '22':
        print("0: Qua X, 1: Qua Y, -1: Ca hai")
        axis = int(input("Chọn trục: "))
        flipped = cv2.flip(img, axis)
        cv2.imshow("Flip", flipped)
        cv2.waitKey(0)

    elif choice == '23':
         # Nhập góc nghiêng từ bàn phím
        angle = float(input("Nhập góc nghiêng (độ): "))
        rad = np.tan(np.radians(angle))
        
        h, w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 1. Nghiêng theo trục X
        # Ma trận: [[1, tan(a), 0], [0, 1, 0]]
        M_x = np.float32([[1, rad, 0], [0, 1, 0]])
        new_w_x = int(w + abs(rad * h))
        shear_x = cv2.warpAffine(img_rgb, M_x, (new_w_x, h))

        # 2. Nghiêng theo trục Y
        # Ma trận: [[1, 0, 0], [tan(a), 1, 0]]
        M_y = np.float32([[1, 0, 0], [rad, 1, 0]])
        new_h_y = int(h + abs(rad * w))
        shear_y = cv2.warpAffine(img_rgb, M_y, (w, new_h_y))

        # 3. Nghiêng cả X và Y
        # Ma trận: [[1, tan(a), 0], [tan(a), 1, 0]]
        M_xy = np.float32([[1, rad, 0], [rad, 1, 0]])
        new_w_xy = int(w + abs(rad * h))
        new_h_xy = int(h + abs(rad * w))
        shear_xy = cv2.warpAffine(img_rgb, M_xy, (new_w_xy, new_h_xy))

        # Hiển thị trên cùng 1 biểu đồ bằng Matplotlib
        plt.figure(figsize=(15, 10))
        plt.suptitle(f"Nghiêng ảnh với góc {angle}°", fontsize=16)

        # Ảnh gốc
        plt.subplot(2, 2, 1)
        plt.imshow(img_rgb)
        plt.title("1. Ảnh gốc")
        plt.axis('on')

        # Nghiêng X
        plt.subplot(2, 2, 2)
        plt.imshow(shear_x)
        plt.title("2. Nghiêng theo trục X (Shear X)")
        plt.axis('on')

        # Nghiêng Y
        plt.subplot(2, 2, 3)
        plt.imshow(shear_y)
        plt.title("3. Nghiêng theo trục Y (Shear Y)")
        plt.axis('on')

        # Nghiêng XY
        plt.subplot(2, 2, 4)
        plt.imshow(shear_xy)
        plt.title("4. Nghiêng cả trục X và Y")
        plt.axis('on')

        plt.tight_layout()
        plt.show()
        cv2.waitKey(0)

    cv2.destroyAllWindows()