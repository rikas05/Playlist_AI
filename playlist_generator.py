import os
import json
import re
import requests
from typing import Optional, List, Dict


class GroqClient:
	"""Minimal Groq API client adapter. Uses environment variables:
	- GROQ_API_URL: base URL for the Groq LLM endpoint (required to actually call API)
	- GROQ_API_KEY: API key for authorization
	- GROQ_MODEL: model name (e.g., 'mixtral-8x7b-32768', 'llama2-70b-4096')

	If `GROQ_API_KEY` is not set, the client returns a simulated response so the
	project can be run locally for demo/testing without network access.
	"""

	def __init__(self, api_url: Optional[str] = None, api_key: Optional[str] = None, model: Optional[str] = None, max_tokens: int = 1200):
		self.api_url = api_url or os.environ.get("GROQ_API_URL")
		self.api_key = api_key or os.environ.get("GROQ_API_KEY")
		self.model = model or os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
		self.max_tokens = max_tokens

	def __call__(self, prompt: str) -> str:
		if not self.api_key or not self.api_url:
			# Simulated response for local testing/demo
			return self._simulate(prompt)

		headers = {
			"Authorization": f"Bearer {self.api_key}",
			"Content-Type": "application/json",
		}
		payload = {
			"model": self.model,
			"messages": [{"role": "user", "content": prompt}],
			"max_tokens": self.max_tokens,
		}

		try:
			resp = requests.post(self.api_url, headers=headers, json=payload, timeout=30)
			resp.raise_for_status()
			data = resp.json()
			# Flexible parsing: different Groq API surfaces may wrap output differently.
			if isinstance(data, dict):
				# common keys might be 'output', 'text', or 'choices'
				if "output" in data:
					return data["output"] if isinstance(data["output"], str) else json.dumps(data["output"])
				if "text" in data:
					return data["text"]
				if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
					c = data["choices"][0]
					if isinstance(c, dict) and "text" in c:
						return c["text"]
					return str(c)
			# Fallback: return raw body
			return resp.text
		except Exception as e:
			return f"[Groq API error] {e}"

	def _simulate(self, prompt: str) -> str:
		# A very small heuristic-based simulator for offline testing.
		# Returns a JSON guide with YouTube search queries
		lower = prompt.lower()
		topic = "the topic"
		prof = "beginner"
		
		if "topic:" in lower:
			try:
				topic = lower.split("topic:")[1].split("\n")[0].strip()
			except Exception:
				pass
		if "proficiency:" in lower:
			try:
				prof = lower.split("proficiency:")[1].split("\n")[0].strip()
			except Exception:
				pass

		simulated_guide = {
			"topic": topic,
			"proficiency": prof,
			"estimated_duration": "3-6 months",
			"learning_path": [
				{
					"step": 1,
					"title": "Fundamentals and Core Concepts",
					"description": "Master the foundational concepts and terminology",
					"duration": "2-4 weeks",
					"youtube_queries": [
						f"{topic} fundamentals tutorial",
						f"{topic} basics for beginners",
						f"{topic} introduction course"
					],
					"key_skills": [
						"Basic terminology",
						"Core principles",
						"Setup and environment"
					]
				},
				{
					"step": 2,
					"title": "Hands-on Practice",
					"description": "Build small projects to reinforce learning",
					"duration": "4-6 weeks",
					"youtube_queries": [
						f"{topic} beginner projects",
						f"{topic} hands-on tutorial",
						f"{topic} practice exercises"
					],
					"key_skills": [
						"Practical implementation",
						"Problem-solving",
						"Debugging basics"
					]
				},
				{
					"step": 3,
					"title": "Advanced Topics",
					"description": "Explore intermediate and advanced concepts",
					"duration": "6-8 weeks",
					"youtube_queries": [
						f"{topic} advanced concepts",
						f"{topic} best practices",
						f"{topic} optimization techniques"
					],
					"key_skills": [
						"Advanced patterns",
						"Performance optimization",
						"Industry standards"
					]
				},
				{
					"step": 4,
					"title": "Capstone Project",
					"description": "Build a comprehensive project showcasing your skills",
					"duration": "4-6 weeks",
					"youtube_queries": [
						f"{topic} project tutorial",
						f"{topic} real-world application",
						f"{topic} portfolio project"
					],
					"key_skills": [
						"Project architecture",
						"Integration skills",
						"Documentation"
					]
				}
			]
		}
		return json.dumps(simulated_guide, indent=2)


PROMPT_TEMPLATE = """
You are an expert learning coach. Create a personalized, structured learning guide for the given topic that is SPECIFICALLY tailored to the user's current proficiency level.

CRITICAL: The learning path MUST adapt based on proficiency level:

- **beginner**: Start from absolute basics, assume NO prior knowledge. Focus on foundational concepts, terminology, setup, and simple hands-on exercises. Use beginner-friendly resources. Duration: 3-6 months.

- **mid/intermediate**: Skip basics. Assume solid fundamentals already mastered. Focus on practical application, intermediate patterns, optimization, and real-world projects. Build on existing knowledge. Duration: 2-4 months.

- **advanced**: Skip fundamentals entirely. Focus on expert-level topics, performance optimization, architecture patterns, advanced techniques, research papers, and production-grade implementations. Assume deep expertise. Duration: 1-3 months.

IMPORTANT: Your response MUST be valid JSON format following this exact structure:

{{
  "topic": "{topic}",
  "proficiency": "{proficiency}",
  "estimated_duration": "X weeks/months",
  "learning_path": [
    {{
      "step": 1,
      "title": "Step Title (must reflect proficiency level)",
      "description": "Clear description of what this step covers (tailored to proficiency)",
      "duration": "X weeks",
      "youtube_queries": [
        "specific search term 1 (include proficiency keywords)",
        "specific search term 2",
        "specific search term 3"
      ],
      "key_skills": [
        "skill 1 (appropriate for proficiency level)",
        "skill 2",
        "skill 3"
      ]
    }}
  ]
}}

Requirements for youtube_queries based on proficiency:
- **beginner**: generate queries that takes a user from zero to foundational understanding
- **mid/intermediate**: assume that the user has already covered basics and is looking to further increase their knowledge and skills; so generate queries that is more advanced than beginners based on the guide
- **advanced**: assume the user is already proficient in the said topic and is looking to deep dive into the complex aspects more than the mid/intermediate; genrate queries accordingly
- Create 3-5 specific, searchable YouTube queries per step
- Include the topic name in each query
- Make queries specific enough to find quality educational content at the RIGHT level

User inputs:
- Topic: {topic}
- Proficiency: {proficiency}

Generate certain number of learning steps that are APPROPRIATE for the proficiency level:
- Beginner: Start from zero, build foundations carefully
- Intermediate: Build on existing knowledge, focus on application
- Advanced: Deep technical content, assume expertise

Each step should have:
1. A clear title reflecting the proficiency level
2. Realistic duration estimate (shorter for advanced learners)
3. 3-5 YouTube search queries with proficiency-appropriate keywords
4. 3-5 key skills matched to the proficiency level

Return ONLY the JSON object, no additional text or markdown formatting.
"""


def generate_guide(topic: str, proficiency: str, client: Optional[GroqClient] = None) -> Dict:
	"""Generate a step-by-step learning guide for `topic` at `proficiency` level.

	Args:
		topic: subject to learn (e.g., "machine learning", "web development")
		proficiency: one of "beginner", "intermediate", "advanced", or free text
		client: optional `GroqClient` instance; if omitted a default client is created

	Returns:
		Dictionary containing structured learning guide with YouTube queries
	"""
	if client is None:
		client = GroqClient()

	# Format the prompt template with user inputs
	formatted = PROMPT_TEMPLATE.format(topic=topic, proficiency=proficiency)

	response = client(formatted)
	
	# Parse JSON response
	try:
		# Clean response if it has markdown code blocks
		cleaned = response.strip()
		if cleaned.startswith("```"):
			cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
			cleaned = re.sub(r'```\s*$', '', cleaned)
		
		guide_data = json.loads(cleaned)
		return guide_data
	except json.JSONDecodeError as e:
		# Fallback: return raw response wrapped in error structure
		return {
			"error": f"Failed to parse JSON: {e}",
			"raw_response": response,
			"topic": topic,
			"proficiency": proficiency
		}


def extract_all_youtube_queries(guide: Dict) -> List[str]:
	"""Extract all YouTube search queries from a guide.

	Args:
		guide: Dictionary containing the learning guide

	Returns:
		List of all YouTube search query strings
	"""
	queries = []
	if "learning_path" in guide:
		for step in guide["learning_path"]:
			if "youtube_queries" in step:
				queries.extend(step["youtube_queries"])
	return queries


def get_queries_for_step(guide: Dict, step_number: int) -> List[str]:
	"""Get YouTube queries for a specific learning step.

	Args:
		guide: Dictionary containing the learning guide
		step_number: The step number (1-indexed)

	Returns:
		List of YouTube search queries for that step
	"""
	if "learning_path" in guide:
		for step in guide["learning_path"]:
			if step.get("step") == step_number:
				return step.get("youtube_queries", [])
	return []


def print_guide_summary(guide: Dict):
	"""Pretty print a summary of the learning guide."""
	if "error" in guide:
		print(f"Error generating guide: {guide['error']}")
		return
	
	print(f"\n{'='*80}")
	print(f"Learning Guide: {guide.get('topic', 'N/A')}")
	print(f"Proficiency Level: {guide.get('proficiency', 'N/A')}")
	print(f"Estimated Duration: {guide.get('estimated_duration', 'N/A')}")
	print(f"{'='*80}\n")
	
	for step in guide.get("learning_path", []):
		print(f"Step {step.get('step')}: {step.get('title')}")
		print(f"  Duration: {step.get('duration')}")
		print(f"  Description: {step.get('description')}")
		print(f"\n  Key Skills:")
		for skill in step.get("key_skills", []):
			print(f"    • {skill}")
		print(f"\n  YouTube Search Queries:")
		for query in step.get("youtube_queries", []):
			print(f"    🔍 {query}")
		print(f"\n{'-'*80}\n")


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(
		description="Generate a step-by-step learning guide with YouTube search queries"
	)
	parser.add_argument("topic", help="Topic to learn, e.g. 'machine learning' or 'React development'")
	parser.add_argument("proficiency", help="Proficiency level: 'beginner', 'intermediate', or 'advanced'")
	parser.add_argument("--json", action="store_true", help="Output raw JSON instead of formatted summary")
	parser.add_argument("--queries-only", action="store_true", help="Output only YouTube queries")
	args = parser.parse_args()

	guide = generate_guide(args.topic, args.proficiency)
	
	if args.json:
		print(json.dumps(guide, indent=2))
	elif args.queries_only:
		queries = extract_all_youtube_queries(guide)
		for i, query in enumerate(queries, 1):
			print(f"{i}. {query}")
	else:
		print_guide_summary(guide)