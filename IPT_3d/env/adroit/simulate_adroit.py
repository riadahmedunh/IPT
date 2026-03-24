import gymnasium as gym
import imageio
import cv2

# Importing gymnasium_robotics registers the Adroit environments so gym.make() can find them
import gymnasium_robotics

# Initialize the Adroit Door environment
env = gym.make("AdroitHandDoor-v1", render_mode="rgb_array")
observation, info = env.reset()

num_steps = 300
fps = 30
output_filename = "adroit_door_simulation.mp4"

writer = imageio.get_writer(output_filename, fps=fps)

print(f"Running the Adroit Door task for {num_steps} steps...")
print("Press 'q' in the video window to quit early.")

for step in range(num_steps):
    # Sample a random action from the 28-dimensional action space
    action = env.action_space.sample()
    
    observation, reward, terminated, truncated, info = env.step(action)
    
    # 1. Capture the frame
    frame_rgb = env.render()
    
    # 2. Write the frame to the MP4 file
    writer.append_data(frame_rgb)
    
    # 3. Convert to BGR and display the live window
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    cv2.imshow("Adroit Door Live Simulation", frame_bgr)
    
    # Wait to match the FPS and check for the 'q' quit command
    if cv2.waitKey(int(1000 / fps)) & 0xFF == ord('q'):
        print("Simulation interrupted by user.")
        break

    # Reset if the task is completed or time runs out
    if terminated or truncated:
        observation, info = env.reset()

# Safely release resources
writer.close()
env.close()
cv2.destroyAllWindows()

print(f"Simulation finished. Video successfully saved to {output_filename}")