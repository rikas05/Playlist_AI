import os
import json
import time
from typing import Dict, List, Optional

try:
    from googleapiclient.discovery import build
except Exception:
    build = None

from playlist_generator import GroqClient


def _safe_int(val):
    try:
        return int(val)
    except Exception:
        return 0


def _is_short(video: Dict) -> bool:
    """Check if a video is a YouTube Short (duration <= 60 seconds).
    
    Returns True if the video appears to be a Short, False otherwise.
    """
    duration = video.get("duration")
    if not duration:
        return False
    
    # Parse ISO 8601 duration format (e.g., "PT1M30S" = 1 min 30 sec)
    try:
        import re
        # Simple regex to extract hours, minutes, seconds from PT format
        match = re.match(r'PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?', duration)
        if match:
            hours = int(match.group(1) or 0)
            minutes = int(match.group(2) or 0)
            seconds = int(match.group(3) or 0)
            total_seconds = hours * 3600 + minutes * 60 + seconds
            return total_seconds <= 60
    except Exception:
        pass
    return False


def deterministic_score(video: Dict) -> int:
    """Simple deterministic scoring used as a fallback.

    Higher is better. Uses viewCount, likeCount, and recency.
    """
    score = 0
    score += _safe_int(video.get("viewCount", 0)) // 1000
    score += _safe_int(video.get("likeCount", 0)) // 100
    # Reward more recent uploads (publishedAt expected ISO8601), newer -> higher
    published = video.get("publishedAt")
    if published:
        try:
            # approximate recency in days
            from datetime import datetime

            dt = datetime.fromisoformat(published.replace("Z", "+00:00"))
            days = (datetime.now(dt.tzinfo) - dt).days
            score += max(0, 365 - days) // 30  # reward within last year
        except Exception:
            pass
    return score


def _build_prompt_for_step(step: Dict, candidates: List[Dict], previously_selected_ids: set) -> str:
    """Create an LLM prompt describing the selection task for a learning step.

    The prompt asks the LLM to return a JSON object listing the top 3 videoIds in order.
    """
    step_info = {
        "step": step.get("step"),
        "title": step.get("title"),
        "description": step.get("description"),
        "duration": step.get("duration"),
        "key_skills": step.get("key_skills", []),
    }

    prompt = (
        "You are an expert learning curator. For the learning step described below, "
        "select the best 3 videos from the candidate list that together provide an effective "
        "learning sequence for this step. Consider relevance to the step, pedagogical order, "
        "video quality signals (views, likes), recency, and diversity of sources.\n\n"
    )
    
    if previously_selected_ids:
        prompt += (
            "IMPORTANT: The following video IDs have already been selected in previous steps. "
            "DO NOT select them again. Choose different videos to ensure variety across the learning path:\n"
            f"{list(previously_selected_ids)}\n\n"
        )
    
    prompt += (
        "Step info:\n"
        f"{json.dumps(step_info, indent=2)}\n\n"
        "Candidates (list of objects). Each object contains: videoId, title, channelTitle, "
        "viewCount, likeCount, publishedAt.\n"
        f"{json.dumps(candidates, indent=2)}\n\n"
        "Return ONLY valid JSON following this exact format:\n"
        "{\n  \"selected_videos\": [\"videoId1\", \"videoId2\", \"videoId3\"]\n}\n"
        "Order the videos so that the first is the recommended starting video for this step."
    )
    return prompt


def _parse_llm_selection(response: str) -> Optional[List[str]]:
    try:
        cleaned = response.strip()
        # strip code fences if present
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`\n ")
        data = json.loads(cleaned)
        if isinstance(data, dict) and "selected_videos" in data:
            sel = data["selected_videos"]
            if isinstance(sel, list):
                return sel
    except Exception:
        return None
    return None


def recommend_for_guide(
    guide: Dict,
    videos_by_query: Dict[str, List[Dict]],
    client: Optional[GroqClient] = None,
    youtube_api_key: Optional[str] = None,
) -> Dict[int, List[Dict]]:
    """Return recommended videos per step.

    - `guide`: dictionary produced by `generate_guide()`
    - `videos_by_query`: mapping `query -> list of video dicts` where each video may include
       'title','videoId','channelTitle' and optionally 'viewCount','likeCount','publishedAt'
    - `client`: optional LLM client; if omitted a default `GroqClient` is created. If the LLM
       can't be called, function falls back to deterministic scoring.
    - `youtube_api_key`: optional API key to fetch full video statistics when missing.

    Returns mapping `step_number -> list of selected video dicts` (3 videos per step).
    """
    if client is None:
        client = GroqClient()

    # If youtube_api_key provided, try to enrich video metadata via Videos: list
    def enrich_stats(all_video_ids: List[str]):
        if not youtube_api_key or build is None:
            return {}
        try:
            youtube = build("youtube", "v3", developerKey=youtube_api_key)
            # chunk by 50 ids
            stats = {}
            for i in range(0, len(all_video_ids), 50):
                chunk = all_video_ids[i : i + 50]
                resp = (
                    youtube.videos()
                    .list(part="statistics,snippet,contentDetails", id=",".join(chunk))
                    .execute()
                )
                for item in resp.get("items", []):
                    vid = item.get("id")
                    stats[vid] = {
                        "viewCount": item.get("statistics", {}).get("viewCount"),
                        "likeCount": item.get("statistics", {}).get("likeCount"),
                        "publishedAt": item.get("snippet", {}).get("publishedAt"),
                        "channelTitle": item.get("snippet", {}).get("channelTitle"),
                        "title": item.get("snippet", {}).get("title"),
                        "duration": item.get("contentDetails", {}).get("duration"),
                    }
            return stats
        except Exception:
            return {}

    # Collect candidates per step
    final = {}
    globally_selected_ids = set()  # Track videos selected across all steps
    
    for step in guide.get("learning_path", []):
        # gather candidates from the queries for this step
        candidates = []
        for q in step.get("youtube_queries", []):
            for v in videos_by_query.get(q, []):
                candidates.append(v.copy())

        # deduplicate by videoId, preserve first occurrence
        seen = set()
        uniq = []
        for v in candidates:
            vid = v.get("videoId")
            if not vid:
                continue
            if vid in seen:
                continue
            seen.add(vid)
            uniq.append(v)

        # enrich stats if possible
        all_ids = [v.get("videoId") for v in uniq if v.get("videoId")]
        stats_map = enrich_stats(all_ids)
        for v in uniq:
            vid = v.get("videoId")
            if vid in stats_map:
                v.update(stats_map[vid])

        # Filter out YouTube Shorts (videos <= 60 seconds) - but only if we have duration data
        uniq_with_duration = [v for v in uniq if v.get("duration")]
        if uniq_with_duration:
            # We have duration data, filter shorts
            uniq_filtered = [v for v in uniq if not _is_short(v)]
            # Only use filtered list if we still have videos left
            if uniq_filtered:
                uniq = uniq_filtered
        # else: no duration data (simulated videos), skip shorts filtering

        # Remove globally selected videos to prevent duplicates
        uniq = [v for v in uniq if v.get("videoId") not in globally_selected_ids]

        # If still no candidates after filtering, use whatever we have
        if not uniq:
            print(f"Warning: No unique videos for step {step.get('step')} after filtering. Using original candidates.")
            # Restore from candidates, excluding only exact global duplicates
            uniq = [v for v in candidates if v.get("videoId") and v.get("videoId") not in globally_selected_ids]
            # Deduplicate again
            seen = set()
            uniq_dedup = []
            for v in uniq:
                vid = v.get("videoId")
                if vid not in seen:
                    seen.add(vid)
                    uniq_dedup.append(v)
            uniq = uniq_dedup

        # Absolute fallback: if STILL no videos, create placeholder
        if not uniq:
            print(f"ERROR: No videos at all for step {step.get('step')}. Creating placeholder.")
            step_num = step.get("step", 0)
            step_title = step.get("title", "Learning Step")
            uniq = [{
                "videoId": f"placeholder_{step_num}",
                "title": f"No videos found for: {step_title}",
                "channelTitle": "System",
                "viewCount": "0",
                "likeCount": "0",
                "publishedAt": "2024-01-01T00:00:00Z",
                "step_title": step.get("title"),
                "step_description": step.get("description"),
            }]

        # Ask LLM to select top 3
        prompt = _build_prompt_for_step(step, uniq, globally_selected_ids)
        llm_resp = client(prompt)
        selected_ids = _parse_llm_selection(llm_resp)

        if not selected_ids:
            # Fallback deterministic selection based on heuristic score
            scored = [(deterministic_score(v), v) for v in uniq]
            scored.sort(key=lambda x: x[0], reverse=True)
            selected = [v for _, v in scored[:3]]
        else:
            # Map selected ids back to full video dicts, in order
            id_map = {v.get("videoId"): v for v in uniq}
            selected = [id_map[sid] for sid in selected_ids if sid in id_map]
            # If LLM returned fewer than 3 valid ids, pad with deterministic choices
            if len(selected) < 3:
                remaining = [v for v in uniq if v.get("videoId") not in {vv.get("videoId") for vv in selected}]
                remaining.sort(key=lambda v: deterministic_score(v), reverse=True)
                for v in remaining:
                    if len(selected) >= 3:
                        break
                    selected.append(v)

        # Ensure we always have at least 1 video (take whatever we have)
        if not selected and uniq:
            selected = uniq[:3]
        
        # Add step metadata to each selected video for clarity in output
        for v in selected:
            v["step_title"] = step.get("title")
            v["step_description"] = step.get("description")
        
        final[step.get("step")] = selected[:3] if selected else []
        
        # Track globally selected videos to prevent duplicates (only if they're real videos)
        for v in selected:
            vid = v.get("videoId")
            if vid and not vid.startswith("placeholder_"):
                globally_selected_ids.add(vid)

        # be kind to APIs if used
        time.sleep(0.1)

    return final


def main():
    import argparse
    from playlist_generator import generate_guide

    parser = argparse.ArgumentParser(description="Recommend 3 videos per guide step using LLM + heuristics")
    parser.add_argument("topic", help="Topic to generate guide for")
    parser.add_argument("proficiency", help="Proficiency level (beginner/mid/advanced)")
    parser.add_argument("--youtube-api-key", default=os.environ.get("YOUTUBE_API_KEY"), help="YouTube Data API key")
    parser.add_argument("--simulate-videos", action="store_true", help="Skip YouTube calls and use simulated candidate videos")
    args = parser.parse_args()

    guide = generate_guide(args.topic, args.proficiency)

    # If simulate, build videos_by_query using the youtube_queries in the guide with dummy metadata
    videos_by_query = {}
    if args.simulate_videos:
        for step in guide.get("learning_path", []):
            for q in step.get("youtube_queries", []):
                videos_by_query[q] = [
                    {
                        "videoId": f"sim_{i}_{q[:10]}",
                        "title": f"{q} - Example Video {i}",
                        "channelTitle": "Example Channel",
                        "viewCount": str(1000 * (5 - i)),
                        "likeCount": str(100 * (5 - i)),
                        "publishedAt": "2024-01-01T00:00:00Z",
                    }
                    for i in range(1, 4)
                ]
    else:
        # If not simulating, try to perform YouTube search for each query using the search utility in test.py is out of scope.
        # For simplicity, we will not call search here — expect caller to provide `videos_by_query` when using real searches.
        print("No `--simulate-videos` provided; offline mode requires pre-fetched `videos_by_query`.\n")
        return

    client = GroqClient()
    rec = recommend_for_guide(guide, videos_by_query, client=client, youtube_api_key=args.youtube_api_key)

    print(json.dumps({"topic": guide.get("topic"), "recommendations": rec}, indent=2))


if __name__ == "__main__":
    main()
