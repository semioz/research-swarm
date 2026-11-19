"""Local PDF fixtures shared by pipeline unit and API tests."""

import pymupdf
import pytest


@pytest.fixture
def pdf_bytes():
    with pymupdf.open() as document:
        for number in range(1, 4):
            page = document.new_page()
            page.insert_text((72, 25), "Repeated running header")
            page.insert_text((72, 100), f"{number} Introduction" if number == 1 else "Body text")
            page.insert_text(
                (72, 150), f"Scientific content on page {number}. This is readable text."
            )
            page.insert_text((72, 820), str(number))
        return document.tobytes()
