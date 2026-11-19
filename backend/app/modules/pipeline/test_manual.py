import asyncio

from app.modules.pipeline.arxiv_client import search_arxiv


async def main():
    papers = await search_arxiv("GRPO", limit=5)

    print(f"Found {len(papers)} papers")

    for paper in papers:
        print("\nTitle:", paper["title"])
        print("Authors:", ", ".join(paper["authors"]))
        print("arXiv ID:", paper["arxiv_id"])
        print("URL:", paper["source_url"])


if __name__ == "__main__":
    asyncio.run(main())
