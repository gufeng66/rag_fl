from pathlib import Path

from ingest import parse_law_paragraphs


def test_parse_law_paragraphs_extracts_articles_with_metadata():
    paragraphs = [
        "中华人民共和国安全生产法",
        "第一章 总则",
        "第一条 为了加强安全生产工作，制定本法。",
        "第二条 在中华人民共和国领域内从事生产经营活动，适用本法。",
        "第二章 生产经营单位的安全生产保障",
        "第三条 安全生产工作坚持中国共产党的领导。",
    ]

    articles = parse_law_paragraphs(paragraphs, source_file="安全生产法.docx")

    assert [article.article for article in articles] == ["第一条", "第二条", "第三条"]
    assert articles[0].law_name == "中华人民共和国安全生产法"
    assert articles[0].chapter == "第一章 总则"
    assert articles[2].chapter == "第二章 生产经营单位的安全生产保障"
    assert articles[0].source_file == "安全生产法.docx"
    assert "加强安全生产工作" in articles[0].text


def test_parse_law_paragraphs_ignores_directory_lines_and_sections():
    paragraphs = [
        "生产安全事故报告和调查处理条例",
        "目录",
        "第一章 总则",
        "第一节 无效章节",
        "第一条 为了规范生产安全事故的报告和调查处理，制定本条例。",
    ]

    articles = parse_law_paragraphs(paragraphs, source_file="条例.docx")

    assert len(articles) == 1
    assert articles[0].article == "第一条"
    assert articles[0].law_name == "生产安全事故报告和调查处理条例"
