from AIController.agent import DDPGAgent

if __name__ == "__main__":
    agent = DDPGAgent()
    loaded = agent.load()
    if loaded:
        print("Model loaded successfully.")
        print(f"Steps trained: {agent.steps_trained}")
        print(f"Noise scale: {agent.noise_scale}")
    else:
        print("No saved model found.")
