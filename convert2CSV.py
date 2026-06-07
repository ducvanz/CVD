import json
import csv

# Tên file đầu vào và đầu ra (bạn có thể thay đổi cho phù hợp với file thực tế của mình)
input_file = 'output/retrieval_results.json'
output_file = 'output.csv'

# Danh sách các cột cần giữ lại từ file JSON
columns_to_keep = [
    "sample_id",
    "qa_key",
    "qa_index",
    "source_dia_id",
    "category",
    "ambiguous_query",
    "rewritten_query",
    "original_question"
]

# Thêm cột 'score' vào danh sách tiêu đề (header) của file CSV
headers = columns_to_keep + ["score"]

try:
    # Mở và đọc dữ liệu từ file JSON
    with open(input_file, 'r', encoding='cp1252') as f:
        data = json.load(f)

    # Mở file CSV để ghi dữ liệu
    with open(output_file, 'w', encoding='cp1252', newline='') as f:
        # Khởi tạo đối tượng DictWriter với các cột đã định nghĩa
        writer = csv.DictWriter(f, fieldnames=headers)

        # Ghi dòng tiêu đề (header) vào file CSV
        writer.writeheader()

        # Duyệt qua từng object trong mảng JSON
        for item in data:
            # Tạo một dictionary chứa dữ liệu của các cột cần giữ lại
            # Sử dụng .get() để tránh lỗi nếu JSON thiếu key nào đó
            row = {col: item.get(col, "") for col in columns_to_keep}
            
            # Khởi tạo giá trị mặc định cho cột 'score' (ở đây đang để trống)
            # Bạn có thể thay đổi thành 0 hoặc None tùy nhu cầu
            row["score"] = "" 
            
            # Ghi dòng dữ liệu vào CSV
            writer.writerow(row)

    print(f"✅ Chuyển đổi thành công! File đã được lưu tại: {output_file}")

except FileNotFoundError:
    print(f"❌ Lỗi: Không tìm thấy file '{input_file}'. Vui lòng đảm bảo file JSON đang nằm cùng thư mục với script.")
except json.JSONDecodeError:
    print("❌ Lỗi: File JSON của bạn đang sai định dạng, không thể đọc được.")
except Exception as e:
    print(f"❌ Đã xảy ra lỗi không xác định: {e}")