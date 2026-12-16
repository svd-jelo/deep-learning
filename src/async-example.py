import asyncio
import time


async def fetch_data(delay):
    print(f"Started fetching data with {delay}s delay")

    # Simulates I/O-bound work, such as network operation
    await asyncio.sleep(delay)

    print("Finished fetching data")
    return f"Data after {delay}s"


def fetch_data2(delay):
    print(f"Started fetching data with {delay}s delay")
    time.sleep(delay)
    print("Finished fetching data")
    return f"Data after {delay}s"

async def main():
    print("Starting main")
    
    # Schedule two tasks concurrently
    task1 = asyncio.create_task(fetch_data(2))
    task2 = asyncio.create_task(fetch_data(3))

    # Wait until both tasks complete
    result1, result2 = await asyncio.gather(task1, task2)

    print(result1)
    print(result2)
    print("Main complete")

def main2():
    print("Starting main2")
    result1_ = fetch_data2(2)
    result2_ = fetch_data2(3)
    print(result1_)
    print(result2_)

if __name__ == "__main__":
    start = time.perf_counter()
    asyncio.run(main())
    end = time.perf_counter()
    print(f"Async elpased time: {end - start:.4f} \n\n")

    start1 = time.perf_counter()
    main2()
    end1 = time.perf_counter()
    print(f"Sync elpased time: {end1 - start1:.4f}")
