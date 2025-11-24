import os
import argparse
import json
from typing import List

try:
    from googleapiclient.discovery import build
except Exception:
    build = None

from dotenv import load_dotenv
load_dotenv(override=True)

from playlist_generator import generate_guide, GroqClient, extract_all_youtube_queries
from video_recommender import recommend_for_guide

youtube_api_key = os.environ.get("YOUTUBE_API_KEY")

def youtube_search(api_key: str, query: str, max_results: int = 3) -> List[dict]:
    """Search YouTube for `query` and return a list of video dicts with title and id."""
    if build is None:
        raise RuntimeError("googleapiclient not installed")

    youtube = build("youtube", "v3", developerKey=api_key)
    req = youtube.search().list(q=query, part="snippet", type="video", maxResults=max_results)
    res = req.execute()
    videos = []
    ids = []
    for item in res.get("items", []):
        vid = item["id"]["videoId"]
        ids.append(vid)

    if not ids:
        return []

    # fetch statistics and snippet for these ids
    vids_resp = youtube.videos().list(part="statistics,snippet", id=",".join(ids)).execute()
    for item in vids_resp.get("items", []):
        videos.append({
            "title": item.get("snippet", {}).get("title"),
            "videoId": item.get("id"),
            "channelTitle": item.get("snippet", {}).get("channelTitle"),
            "viewCount": item.get("statistics", {}).get("viewCount"),
            "likeCount": item.get("statistics", {}).get("likeCount"),
            "publishedAt": item.get("snippet", {}).get("publishedAt"),
        })
    return videos


def main(topic: str, proficiency: str, youtube_api_key: str = None):
    client = GroqClient()
    guide = generate_guide(topic, proficiency, client=client)

    # Extract queries
    queries = extract_all_youtube_queries(guide)

    if not queries:
        print("No YouTube queries found in generated guide.")
        return

    print(f"Found {len(queries)} YouTube queries.\n")

    # Build videos_by_query mapping (query -> list of video dicts with stats)
    videos_by_query = {}

    if youtube_api_key and build is not None:
        print("Searching YouTube for each query (using YOUTUBE_API_KEY)...\n")
        youtube = build("youtube", "v3", developerKey=youtube_api_key)
        for q in queries:
            print(f"Query: {q}")
            try:
                videos = youtube_search(youtube_api_key, q, max_results=5)
                videos_by_query[q] = videos
                if not videos:
                    print("  No results found.")
                for v in videos:
                    print(f"  - {v['title']}  (https://www.youtube.com/watch?v={v['videoId']})")
            except Exception as e:
                print(f"  Search failed: {e}")
            print()
    else:
        # Fallback: simulate candidate videos for each query
        print("No `YOUTUBE_API_KEY` provided or `googleapiclient` missing; using simulated candidates.\n")
        for q in queries:
            simulated = []
            for i in range(1, 6):
                simulated.append({
                    "videoId": f"sim_{abs(hash(q)) % 10000}_{i}",
                    "title": f"{q} - Example Video {i}",
                    "channelTitle": "Example Channel",
                    "viewCount": str(1000 * (6 - i)),
                    "likeCount": str(100 * (6 - i)),
                    "publishedAt": "2024-01-01T00:00:00Z",
                })
            videos_by_query[q] = simulated

    # Call recommender to get final 3 videos per step
    print("\nBuilding final recommendations using the recommender...\n")
    recommendations = recommend_for_guide(guide, videos_by_query, client=GroqClient(), youtube_api_key=youtube_api_key)

    out = {"topic": guide.get("topic"), "proficiency": guide.get("proficiency"), "recommendations": recommendations}
    with open("recommendations.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Saved recommendations to recommendations.json\n")
    # print a short human-readable summary
    for step_num, vids in recommendations.items():
        if vids and len(vids) > 0:
            step_title = vids[0].get("step_title", f"Step {step_num}")
            step_desc = vids[0].get("step_description", "")
            print(f"Step {step_num}: {step_title}")
            if step_desc:
                print(f"  {step_desc}")
        else:
            print(f"Step {step_num} recommendations:")
        
        if not vids:
            print("  (no candidates)")
        for v in vids:
            print(f"  - {v.get('title')} (https://www.youtube.com/watch?v={v.get('videoId')})")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate guide, extract YouTube queries, and optionally search YouTube for videos")
    parser.add_argument("topic", help="Topic to generate guide for")
    parser.add_argument("proficiency", help="Proficiency level (e.g., beginner, mid, advanced)")
    parser.add_argument("--youtube-api-key", default=os.environ.get("YOUTUBE_API_KEY"), help="YouTube Data API v3 key (or set YOUTUBE_API_KEY env var)")
    args = parser.parse_args()

    main(args.topic, args.proficiency, youtube_api_key=args.youtube_api_key)
