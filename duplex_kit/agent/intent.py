"""Route explicit commands only after the user's speech is committed."""
import re
import unicodedata


def normalize(text):
    return re.sub(r"[\s、。，,！!？?]+", "", unicodedata.normalize("NFKC", text))


def dismisses_panel(text):
    return bool(re.fullmatch(
        r"(?:はい|うん|じゃあ|ありがとう|もう|それじゃ|では|オーケー|いいよ)*"
        r"(?:(?:この|その|右の|右側の)?(?:パネル|資料|画面|検索結果|レポート|スクショ|画像|それ|これ|表示)(?:は|を|も)?)?"
        r"(?:もう)?(?:閉じて|とじて|非表示にして|(?:元|もと)に(?:戻して|戻る|もどして|もどる)|会話に戻って|元の画面に戻して)"
        r"(?:も?いいよ|ください|下さい|くれる|もらえる|ね|大丈夫|ありがとう)*", normalize(text)))


def wants_report(text):
    return bool(re.search(
        r"(?:レポート|報告書)(?:[をにで]?(?:まとめ|作って|作成|お願い|出して|書いて|して|ちょうだい|ください|表示)|[。！？?]?$)"
        r"|詳細にまとめて|\b(?:write|prepare|make|give me) (?:a )?(?:detailed )?report\b", text, re.I))


def refers_to_panel(text):
    return bool(re.search(
        r"その(?:結果|資料|画像|画面|レポート|内容|中|説明|数字|高さ|部分|検索|理由)|(?:これ|それ)(?:は|を|の|って|について)"
        r"|そこ(?:に|の|で)|さっきの|もう少し詳しく|要点|一番目|二番目|今の(?:結果|資料|レポート|説明)", text
    ))


def web_subject(text):
    text = re.sub(r"[、。！!？?]+$", "", text.strip())
    if wants_report(text):
        text = re.sub(r"(?<=調べて).*(?:レポート|報告書).*|(?<=検索して).*(?:レポート|報告書).*", "", text)
    match = re.fullmatch(
        r"(?:(?:ネット|ウェブ|ウエブ|インターネット|web)で)?(.{2,80}?)(?:について|を|のことを)?"
        r"(?:(?:ネット|ウェブ|ウエブ|インターネット|web)で)?(?:調べて|検索して|探して|検索)"
        r"(?:みて|ください|下さい|くれる|ほしい|もらえる|くださいませんか|ほしいです|お願い|くれますか|もらえますか)*", text, re.I)
    return match[1].strip() if match else ""


def panel_action(session, text):
    if session.agent_enabled is not True or not text:
        return ""
    panel = session.panel_open is True
    if panel and dismisses_panel(text):
        return "dismiss"
    subject = web_subject(text)
    if subject and re.search(r"画像|写真|イラスト", subject):
        return "images" if session.agent_images is True else ""
    if session.agent_web is True and subject:
        return "web"
    if wants_report(text):
        return "report"
    if panel and refers_to_panel(text):
        return "followup"
    return ""
