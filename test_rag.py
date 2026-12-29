"""Simple tests for the RAG project. Run: python3 -m unittest test_rag.py"""

import unittest
from pathlib import Path

from rag import RagIndex, load_index, split_into_chunks, tokenize

DOCS = Path(__file__).parent / "sample_docs"


class TestRag(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = load_index(DOCS)

    def test_tokenize_removes_stop_words(self):
        self.assertEqual(tokenize("What is RAG?"), ["rag"])

    def test_chunks_are_created(self):
        chunks = split_into_chunks("One sentence here. Another sentence follows.")
        self.assertTrue(chunks)

    def test_documents_loaded(self):
        self.assertGreater(len(self.index.chunks), 0)

    def test_rag_question_finds_rag_document(self):
        answer = self.index.answer("What is RAG and how does it use documents?")
        self.assertIn("what_is_rag.txt", answer)

    def test_fabric_question_finds_fabric_document(self):
        answer = self.index.answer("What is Microsoft Fabric and OneLake?")
        self.assertIn("microsoft_fabric.txt", answer)

    def test_unknown_question_says_not_found(self):
        answer = self.index.answer("zebra quantum banana spaceship")
        self.assertIn("could not find", answer)


if __name__ == "__main__":
    unittest.main()
