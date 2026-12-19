"""
API-Key-Free Real-Time Weather Forecast Tool (Open-Meteo) for DuplexKit.

Uses Open-Meteo Geocoding + Forecast APIs over standard library urllib (zero extra deps),
with a fast built-in coordinate lookup for major Japanese cities/prefectures.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple
import urllib.parse
import urllib.request

from duplex_kit.runtime.tool_executor import AsyncToolExecutor

# Fast built-in coordinates for common Japanese cities (avoids extra geocoding round-trip)
_JP_CITY_COORDS: Dict[str, Tuple[str, float, float]] = {
    "東京": ("東京", 35.6762, 139.6503),
    "東京都": ("東京", 35.6762, 139.6503),
    "tokyo": ("東京", 35.6762, 139.6503),
    "新宿": ("東京（新宿）", 35.6895, 139.6917),
    "渋谷": ("東京（渋谷）", 35.6580, 139.7016),
    "横浜": ("横浜", 35.4437, 139.6380),
    "神奈川": ("横浜", 35.4437, 139.6380),
    "千葉": ("千葉", 35.6074, 140.1065),
    "さいたま": ("さいたま", 35.8617, 139.6455),
    "埼玉": ("さいたま", 35.8617, 139.6455),
    "大阪": ("大阪", 34.6937, 135.5023),
    "大阪府": ("大阪", 34.6937, 135.5023),
    "osaka": ("大阪", 34.6937, 135.5023),
    "京都": ("京都", 35.0116, 135.7681),
    "神戸": ("神戸", 34.6901, 135.1955),
    "名古屋": ("名古屋", 35.1815, 136.9066),
    "愛知": ("名古屋", 35.1815, 136.9066),
    "札幌": ("札幌", 43.0618, 141.3545),
    "北海道": ("札幌", 43.0618, 141.3545),
    "仙台": ("仙台", 38.2682, 140.8694),
    "宮城": ("仙台", 38.2682, 140.8694),
    "福岡": ("福岡", 33.5902, 130.4017),
    "博多": ("福岡", 33.5902, 130.4017),
    "広島": ("広島", 34.3853, 132.4553),
    "那覇": ("那覇", 26.2124, 127.6809),
    "沖縄": ("那覇", 26.2124, 127.6809),
    "金沢": ("金沢", 36.5613, 136.6562),
    "新潟": ("新潟", 37.9162, 139.0364),
    "長野": ("長野", 36.6486, 138.1942),
    "静岡": ("静岡", 34.9756, 138.3828),
    "鹿児島": ("鹿児島", 31.5966, 130.5571),
    "熊本": ("熊本", 32.8031, 130.7079),
}

_WMO_JA: Dict[int, str] = {
    0: "快晴",
    1: "おおむね晴れ",
    2: "晴れ時々曇り",
    3: "曇り",
    45: "霧",
    48: "着氷性の霧",
    51: "弱い霧雨",
    53: "霧雨",
    55: "強い霧雨",
    61: "小雨",
    63: "雨",
    65: "強い雨",
    66: "弱い凍雨",
    67: "凍雨",
    71: "小雪",
    73: "雪",
    75: "大雪",
    77: "霧雪",
    80: "にわか雨",
    81: "やや強い雨",
    82: "激しい雨",
    85: "にわか雪",
    86: "強い雪",
    95: "雷雨",
    96: "ひょうを伴う雷雨",
    99: "激しい雷雨",
}


def _http_get_json(url: str, timeout_sec: float = 6.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "DuplexKit/1.0 (Open-Meteo Weather Tool)"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_location(location: str, timeout_sec: float = 5.0) -> Optional[Tuple[str, float, float]]:
    clean = (location or "東京").strip()
    if not clean:
        clean = "東京"

    key = clean.lower()
    if clean in _JP_CITY_COORDS:
        return _JP_CITY_COORDS[clean]
    if key in _JP_CITY_COORDS:
        return _JP_CITY_COORDS[key]

    # Strip trailing 市 / 県 / 府 / 都 for quick lookup
    trimmed = clean.rstrip("市県府都区")
    if trimmed and trimmed in _JP_CITY_COORDS:
        return _JP_CITY_COORDS[trimmed]

    # Fallback to Open-Meteo Geocoding API (supports Japanese & global city names)
    q = urllib.parse.urlencode({"name": clean, "count": 1, "language": "ja", "format": "json"})
    data = _http_get_json(f"https://geocoding-api.open-meteo.com/v1/search?{q}", timeout_sec=timeout_sec)
    results = data.get("results") or []
    if not results:
        return None
    top = results[0]
    name = str(top.get("name") or clean)
    return name, float(top["latitude"]), float(top["longitude"])


def fetch_weather(location: str = "東京", timeout_sec: float = 6.0) -> Dict[str, Any]:
    """
    指定都市の現在の天気と今日・明日の天気予報を Open-Meteo API から取得する.
    API キー不要・無料。
    """
    loc = (location or "東京").strip() or "東京"
    try:
        resolved = _resolve_location(loc, timeout_sec=timeout_sec)
        if resolved is None:
            return {"error": f"地域「{loc}」の位置情報が見つかりませんでした。", "location": loc}

        display_name, lat, lon = resolved
        params = urllib.parse.urlencode(
            {
                "latitude": f"{lat:.4f}",
                "longitude": f"{lon:.4f}",
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "Asia/Tokyo",
                "forecast_days": 2,
            }
        )
        data = _http_get_json(f"https://api.open-meteo.com/v1/forecast?{params}", timeout_sec=timeout_sec)
        cur = data.get("current") or {}
        daily = data.get("daily") or {}

        cur_code = int(cur.get("weather_code", -1))
        daily_codes = daily.get("weather_code") or []
        daily_tmax = daily.get("temperature_2m_max") or []
        daily_tmin = daily.get("temperature_2m_min") or []
        daily_pop = daily.get("precipitation_probability_max") or []
        daily_dates = daily.get("time") or []

        today_info: Dict[str, Any] = {}
        if daily_codes:
            today_info = {
                "date": daily_dates[0] if len(daily_dates) > 0 else "今日",
                "weather": _WMO_JA.get(int(daily_codes[0]), "不明"),
                "max_temp_c": daily_tmax[0] if len(daily_tmax) > 0 else None,
                "min_temp_c": daily_tmin[0] if len(daily_tmin) > 0 else None,
                "rain_prob_pct": daily_pop[0] if len(daily_pop) > 0 else None,
            }

        tomorrow_info: Dict[str, Any] = {}
        if len(daily_codes) > 1:
            tomorrow_info = {
                "date": daily_dates[1] if len(daily_dates) > 1 else "明日",
                "weather": _WMO_JA.get(int(daily_codes[1]), "不明"),
                "max_temp_c": daily_tmax[1] if len(daily_tmax) > 1 else None,
                "min_temp_c": daily_tmin[1] if len(daily_tmin) > 1 else None,
                "rain_prob_pct": daily_pop[1] if len(daily_pop) > 1 else None,
            }

        return {
            "location": display_name,
            "current": {
                "weather": _WMO_JA.get(cur_code, "不明"),
                "temperature_c": cur.get("temperature_2m"),
                "humidity_pct": cur.get("relative_humidity_2m"),
                "wind_speed_kmh": cur.get("wind_speed_10m"),
            },
            "today": today_info,
            "tomorrow": tomorrow_info,
        }
    except Exception as exc:
        return {
            "location": loc,
            "error": f"天気情報の取得に失敗しました: {exc}",
        }


def register_default_weather_tool(executor: AsyncToolExecutor) -> None:
    """Register the live Open-Meteo `get_weather` tool on an AsyncToolExecutor."""
    executor.register_tool(
        name="get_weather",
        description="指定した都市や地域の現在の天気と今日・明日の天気予報（気温・降水確率）を取得する",
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "都市名または都道府県名（例: 東京、大阪、札幌、福岡）。指定がなければ東京。",
                }
            },
            "required": ["location"],
        },
        handler=fetch_weather,
    )
