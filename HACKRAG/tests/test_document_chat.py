import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from HACKRAG import main


class DocumentChatTests(unittest.TestCase):
    def setUp(self):
        embedding = patch.object(main, "get_embeddings_model", side_effect=AssertionError("Small files fit in context"))
        embedding.start()
        self.addCleanup(embedding.stop)
        self.resume = "Software engineer with experience in Java and PostgreSQL. Worked at Aster Labs."
        self.project = "The classifier handles 14 categories. Evaluation accuracy was 90.01%."
        self.other_project = "The baseline classifier handles 8 categories. Evaluation accuracy was 87%."
        self.index = main.DocumentIndex(
            embeddings=np.eye(3),
            chunks=[
                Document(page_content=self.resume, metadata={"filename": "resume.txt"}),
                Document(page_content=self.project, metadata={"filename": "project.txt", "page": 0}),
                Document(page_content=self.other_project, metadata={"filename": "baseline.txt"}),
            ],
            filenames=["resume.txt", "project.txt", "baseline.txt"],
        )

    def test_different_question_styles_get_direct_answers(self):
        cases = [
            ("what is this document abou", "It is a software engineer résumé.", [self.resume]),
            ("Give me the gist in a sentence", "It describes a software engineer's experience.", [self.resume]),
            ("Who was the employer?", "Aster Labs.", [self.resume]),
            ("Which technologies are listed?", "Java and PostgreSQL.", [self.resume]),
            ("How do the classifiers compare?", "One handles 14 categories and the baseline handles 8.",
             [self.project, self.other_project]),
            ("What is their difference in category count?", "6 categories.", [self.project, self.other_project]),
        ]
        for question, answer, quotes in cases:
            with self.subTest(question=question), patch.object(main, "invoke_model") as model:
                model.side_effect = lambda prompt, schema: schema.model_validate(
                    {"Answer": answer, "Excerpts": quotes, "Supported": True}
                )
                result = main.answer_document_question(self.index, question)
                self.assertEqual(result.text, answer)
                self.assertEqual([quote for quote, _ in result.excerpts], quotes)
                self.assertEqual(model.call_count, 2)

    def test_absent_or_unverified_evidence_gives_no_answer(self):
        for quotes, expects_check in (([], False), (["The pandemic caused a recession."], False), ([self.resume], True)):
            with self.subTest(quotes=quotes), patch.object(main, "invoke_model") as model:
                model.side_effect = lambda prompt, schema: schema.model_validate(
                    {"Answer": "Global GDP fell by 3.5%.", "Excerpts": quotes, "Supported": False}
                )
                result = main.answer_document_question(self.index, "How did COVID affect the economy?")
                self.assertFalse(result.text)
                self.assertFalse(result.excerpts)
                self.assertEqual(model.call_count, 2 if expects_check else 1)

    def test_follow_up_uses_recent_questions_as_context(self):
        with patch.object(main, "invoke_model") as model:
            model.side_effect = lambda prompt, schema: schema.model_validate(
                {"Answer": "90.01%.", "Excerpts": [self.project], "Supported": True}
            )
            result = main.answer_document_question(
                self.index, "How accurate was it?", previous_questions=["What did the new classifier do?"]
            )
            self.assertEqual(result.text, "90.01%.")
            for call in model.call_args_list:
                self.assertIn("What did the new classifier do?", call.args[0])
                self.assertIn("How accurate was it?", call.args[0])

    def test_unrelated_quotes_cannot_support_an_answer_echoing_the_question(self):
        with patch.object(main, "invoke_model") as model:
            model.side_effect = lambda prompt, schema: schema.model_validate({
                "Answer": "The impact of COVID-19 on world GDP was a contraction.",
                "Excerpts": [self.resume, self.project],
                "Supported": True,
            })
            result = main.answer_document_question(self.index, "What was the impact of COVID-19 on world GDP?")
            self.assertFalse(result.text)
            self.assertFalse(result.excerpts)

    def test_long_file_search_also_includes_other_files(self):
        documents = [
            Document(page_content=f"Section {i}", metadata={"filename": "long.txt"})
            for i in range(10)
        ]
        second_file = Document(page_content="Comparison data", metadata={"filename": "short.txt"})
        documents.insert(8, second_file)
        index = main.DocumentIndex(np.eye(11), documents, ["long.txt", "short.txt"])
        with patch.object(main, "rank_sections", return_value=np.arange(11)):
            selected = main.document_sections(index, "Compare them", ())
        self.assertIn(second_file, selected)
        self.assertEqual(len(selected), main.MAX_DOCUMENT_SECTIONS)
        self.assertEqual(selected[:3], documents[:3])

    def test_chat_renders_answer_sources_and_follow_up(self):
        app = AppTest.from_file("HACKRAG/main.py", default_timeout=35).run()
        app.session_state["workspaces"][main.DOCUMENT_MODE].index = self.index
        app.run()
        with patch.object(main.Client, "generate") as model:
            model.side_effect = [
                SimpleNamespace(response='{"Answer":"Aster Labs.","Excerpts":["Worked at Aster Labs."]}'),
                SimpleNamespace(response='{"Supported":true}'),
                SimpleNamespace(response='{"Answer":"Java and PostgreSQL.","Excerpts":["Software engineer with experience in Java and PostgreSQL."]}'),
                SimpleNamespace(response='{"Supported":true}'),
            ]
            app.chat_input[0].set_value("Who was the employer?").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.chat_message[1].expander[0].label, "Source excerpts")
            app.chat_input[0].set_value("And what technologies did they use?").run()
            self.assertFalse(app.exception)
            self.assertIn("Java and PostgreSQL", app.chat_message[3].markdown[0].value)
            self.assertIn("Who was the employer?", model.call_args_list[2].kwargs["prompt"])
            self.assertIn("Previous answer: Aster Labs.", model.call_args_list[2].kwargs["prompt"])


if __name__ == "__main__":
    unittest.main()
