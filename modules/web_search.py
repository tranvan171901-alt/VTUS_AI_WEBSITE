import re
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def clean_text(text: str, max_chars: int = 1200) -> str:
    """Làm sạch khoảng trắng thừa và giới hạn độ dài để không làm quá tải AI."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) > max_chars:
        return cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


def fetch_page_snippet(url: str, timeout: int = 6, max_chars: int = 1000) -> str:
    """Đọc nội dung chính của một trang web và bỏ qua menu, script, quảng cáo."""
    if not url or not url.startswith(("http://", "https://")):
        return ""

    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()

        # Bỏ qua nếu không phải trang HTML (ví dụ file PDF hoặc ảnh)
        content_type = response.headers.get("Content-Type", "")
        if "text/html" not in content_type:
            return ""

        soup = BeautifulSoup(response.text, "html.parser")

        # Xóa các thẻ gây nhiễu
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()

        # Ưu tiên lấy nội dung từ các đoạn văn bản <p>
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        joined_text = " ".join(p for p in paragraphs if len(p) > 40)

        return clean_text(joined_text, max_chars=max_chars)

    except requests.RequestException:
        # Lỗi mạng, timeout hoặc bị chặn 403 -> trả về rỗng để app vẫn chạy tiếp
        return ""
    except Exception:
        return ""


def search_web(query: str, max_results: int = 4, deep_read: bool = False) -> dict:
    """
    Tìm kiếm thông tin trên Internet và trả về cấu trúc dữ liệu sạch.

    Tham số:
        query: Câu hỏi hoặc từ khóa cần tìm.
        max_results: Số lượng kết quả tối đa (mặc định 4).
        deep_read: Nếu True, sẽ truy cập vào top 2 trang để đọc thêm nội dung chi tiết.

    Trả về:
        dict gồm:
            - ok (bool): Tìm kiếm có thành công hay không
            - results (list[dict]): Danh sách {title, url, snippet}
            - context_text (str): Chuỗi định dạng sẵn để đưa vào brain.py
            - error (str | None): Thông báo lỗi nếu có
    """
    query = (query or "").strip()
    if not query:
        return {
            "ok": False,
            "results": [],
            "context_text": "",
            "error": "Từ khóa tìm kiếm trống.",
        }

    raw_results = []
    try:
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, region="vn-vi", max_results=max_results))
    except Exception as e:
        return {
            "ok": False,
            "results": [],
            "context_text": "",
            "error": f"Không thể kết nối công cụ tìm kiếm: {e}",
        }

    if not raw_results:
        return {
            "ok": True,
            "results": [],
            "context_text": "Không tìm thấy kết quả phù hợp trên Internet.",
            "error": None,
        }

    cleaned_results = []
    context_blocks = []

    for index, item in enumerate(raw_results, start=1):
        title = clean_text(item.get("title", "Không có tiêu đề"), max_chars=150)
        url = item.get("href", "")
        snippet = clean_text(item.get("body", ""), max_chars=450)

        # Nếu bật deep_read, đọc thêm nội dung từ 2 trang đầu tiên
        if deep_read and index <= 2 and url:
            extra_text = fetch_page_snippet(url, max_chars=900)
            if len(extra_text) > len(snippet):
                snippet = extra_text

        cleaned_results.append(
            {
                "title": title,
                "url": url,
                "snippet": snippet,
            }
        )

        context_blocks.append(
            f"[Nguồn {index}] {title}\n"
            f"URL: {url}\n"
            f"Nội dung: {snippet}"
        )

    return {
        "ok": True,
        "results": cleaned_results,
        "context_text": "\n\n---\n\n".join(context_blocks),
        "error": None,
    }


# Chạy thử trực tiếp file này để kiểm tra
if __name__ == "__main__":
    test_data = search_web("giá vàng hôm nay tại Việt Nam", max_results=3, deep_read=False)
    print("Trạng thái:", test_data["ok"])
    print("Lỗi:", test_data["error"])
    print("\n--- NGỮ CẢNH ĐƯA VÀO AI ---\n")
    print(test_data["context_text"])