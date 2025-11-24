from flask import Flask, request, jsonify
from flask_cors import CORS
import os

from playlist_generator import generate_guide, GroqClient
from video_recommender import recommend_for_guide
from test import youtube_search

try:
    from googleapiclient.discovery import build
except Exception:
    build = None

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend requests

@app.route('/generate', methods=['POST'])
def generate():
    """API endpoint to generate learning path with video recommendations."""
    try:
        data = request.json
        topic = data.get('topic')
        proficiency = data.get('proficiency', 'beginner')
        
        if not topic:
            return jsonify({'error': 'Topic is required'}), 400

        # Generate the learning guide
        client = GroqClient()
        guide = generate_guide(topic, proficiency, client=client)
        
        print(f"\nGenerated guide for '{topic}' at '{proficiency}' level")
        print(f"Guide keys: {list(guide.keys())}")
        if 'learning_path' in guide:
            print(f"Learning path has {len(guide['learning_path'])} steps")
            for i, step in enumerate(guide['learning_path'], 1):
                queries = step.get('youtube_queries', [])
                print(f"  Step {i}: {step.get('title', 'N/A')} - {len(queries)} queries")
        else:
            print("WARNING: No 'learning_path' in guide!")

        # Extract YouTube queries
        from playlist_generator import extract_all_youtube_queries
        queries = extract_all_youtube_queries(guide)
        print(f"\nExtracted {len(queries)} YouTube queries from guide")

        # Build videos_by_query
        videos_by_query = {}
        youtube_api_key = os.environ.get("YOUTUBE_API_KEY")

        if youtube_api_key and build is not None:
            # Real YouTube search
            print(f"Using YouTube API (key found)")
            for q in queries:
                try:
                    videos = youtube_search(youtube_api_key, q, max_results=5)
                    videos_by_query[q] = videos
                    print(f"  Query '{q}': {len(videos)} videos fetched")
                except Exception as e:
                    print(f"  YouTube search failed for '{q}': {e}")
                    videos_by_query[q] = []
        else:
            # Simulated videos
            print(f"Using simulated videos (no YouTube API key)")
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
                        # Don't include duration for simulated videos - they won't be filtered as shorts
                    })
                videos_by_query[q] = simulated
                print(f"  Generated {len(simulated)} simulated videos for query: {q}")
        
        print(f"\nTotal queries with videos: {len([q for q in videos_by_query if videos_by_query[q]])}")

        print(f"\nGenerating recommendations for {len(queries)} queries...")
        print(f"Guide has {len(guide.get('learning_path', []))} steps")
        
        recommendations = recommend_for_guide(
            guide, 
            videos_by_query, 
            client=client, 
            youtube_api_key=youtube_api_key
        )
        
        print(f"\nRecommendations generated:")
        total_videos = 0
        for step_num, vids in recommendations.items():
            print(f"  Step {step_num}: {len(vids)} videos")
            total_videos += len(vids)
        print(f"Total videos recommended: {total_videos}")
        
        if total_videos == 0:
            print("\nWARNING: No videos were recommended! Check the logs above for issues.")

        # Return the response
        result = {
            "topic": guide.get("topic"),
            "proficiency": guide.get("proficiency"),
            "recommendations": recommendations
        }
        
        print(f"\nReturning result with {len(result['recommendations'])} steps")
        return jsonify(result)

    except Exception as e:
        print(f"Error in /generate: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'ok'})


@app.route('/test', methods=['GET'])
def test():
    """Test endpoint to verify backend is working."""
    return jsonify({
        'status': 'ok',
        'message': 'Backend is running',
        'has_youtube_api': bool(os.environ.get("YOUTUBE_API_KEY")),
        'has_groq_api': bool(os.environ.get("GROQ_API_KEY")),
        'groq_url': os.environ.get("GROQ_API_URL", "not set"),
    })


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Learning Playlist API Server")
    print("="*60)
    print("\nServer running at: http://localhost:5000")
    print("\nEndpoints:")
    print("  POST /generate - Generate learning path")
    print("  GET  /health   - Health check")
    print("\nTo use the frontend:")
    print("  1. Open frontend.html in your browser")
    print("  2. Enter a topic and proficiency level")
    print("  3. Click 'Generate Learning Path'")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
