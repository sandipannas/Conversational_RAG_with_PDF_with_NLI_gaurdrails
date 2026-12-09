import unittest

from core.ingestion import build_evidence_chunks, load_uploaded_document


class IngestionTests(unittest.TestCase):
    def test_txt_line_metadata_is_preserved(self):
        content = b"First statement.\nSecond statement.\nThird statement."
        document, pages = load_uploaded_document("sample.txt", content)
        chunks = build_evidence_chunks(document, pages, chunk_size=24, overlap=4)

        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(document.file_type, "txt")
        self.assertTrue(all(chunk.filename == "sample.txt" for chunk in chunks))
        self.assertTrue(all(chunk.line_start is not None for chunk in chunks))
        self.assertTrue(all(chunk.char_end > chunk.char_start for chunk in chunks))

    def test_empty_txt_is_rejected(self):
        with self.assertRaises(ValueError):
            load_uploaded_document("empty.txt", b"  \n  ")


if __name__ == "__main__":
    unittest.main()
