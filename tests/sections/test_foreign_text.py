import unittest

from indefinite_articles.sections.foreign_text import is_foreign


class IsForeignTests(unittest.TestCase):
    def test_other_languages(self) -> None:
        for text in (
            "Was bringen die Proteste? Die Regierung will das Gesetz nicht ändern und hofft auf eine Einigung.",
            "Le gouvernement a annoncé une réforme des retraites pour les salariés du secteur public.",
            "El gobierno anunció una reforma de las pensiones para los trabajadores del sector público.",
            "Serbian tehdasräjähdyksen tutkinta jatkuu, mutta syy ei ole vielä selvinnyt, kertoo poliisi, joka "
            "tutkii asiaa.",
            "Выборы в парламент пройдут в сентябре",
            "東京で新しい展覧会が始まる",
            "افتتاح معرض جديد في القاهرة",
        ):
            with self.subTest(text=text):
                self.assertIs(is_foreign(text), True)

    def test_english(self) -> None:
        for text in (
            "Who is Al Capone? The story of Al and his brother Al, from La Paz to El Paso and El Salvador",
            "Scotland's leader says it's Israel's decision and that the UK's role is over",
            "How the word 選挙 came to mean election",
        ):
            with self.subTest(text=text):
                self.assertIs(is_foreign(text), False)

    def test_too_short_to_tell(self) -> None:
        for text in ("", "42", "Cosmopolitan v5.0", "Kernel Panic"):
            with self.subTest(text=text):
                self.assertIsNone(is_foreign(text))


if __name__ == "__main__":
    unittest.main()
