# Video Generation Tool - Setup & Advanced Integration

## 🚀 Quick Start

### Basic Installation
```bash
# Install required dependencies
pip install numpy pillow scipy imageio

# Optional: For video encoding support
pip install imageio[ffmpeg]
```

### Run the Tool
```python
from video_generator_tool import VideoGenerator

# Create generator
generator = VideoGenerator(width=512, height=512, fps=24)

# Generate video
video_path = generator.generate_video(
    prompt="A serene mountain landscape with flowing aurora borealis lights",
    duration=5.0,
    output_path="my_video.mp4"
)
```

---

## 📊 Architecture Overview

### 1. **NLP Module** (Natural Language Processing)
- **Purpose**: Converts text prompts into structured scene descriptions
- **Key Components**:
  - Tokenization and sentence splitting
  - Keyword extraction and entity recognition
  - Attribute mapping (colors, actions, emotions, lighting)
  - Scene sequencing and distribution

- **How It Works**:
  ```
  Prompt Input
      ↓
  Sentence Splitting
      ↓
  Keyword Extraction (colors, objects, actions)
      ↓
  Scene Generation
      ↓
  Effect Suggestion
  ```

### 2. **CNN Module** (Convolutional Neural Networks)
- **Purpose**: Generates visual frames based on scene descriptions
- **Key Components**:
  - Base canvas generation with gradient backgrounds
  - Learned pattern application (Gabor filters, edge detection)
  - Object representation and placement
  - Dynamic effect rendering

- **Techniques Used**:
  - **Convolution**: 2D spatial filtering for pattern generation
  - **Feature Maps**: Simulating learned visual features
  - **Activation Functions**: Non-linear transformations
  - **Pooling**: Spatial dimension reduction (via downsampling)

### 3. **Video Assembly Module**
- **Purpose**: Combines frames into video files
- **Supports**:
  - MP4 video output via FFmpeg
  - PNG frame sequences as fallback
  - Metadata JSON generation
  - FPS and duration control

---

## 🎨 Advanced Integration with Real Models

### Option 1: Stable Diffusion Integration
```python
from diffusers import StableDiffusionPipeline
import torch

class AdvancedCNNGenerator:
    def __init__(self, model_id="runwayml/stable-diffusion-v1-5"):
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16
        )
        self.pipe = self.pipe.to("cuda")
    
    def generate_frame(self, scene_description, frame_number):
        """Generate high-quality frame using Stable Diffusion"""
        prompt = self._enhance_prompt(scene_description, frame_number)
        
        image = self.pipe(
            prompt,
            height=512,
            width=512,
            num_inference_steps=50,
            guidance_scale=7.5
        ).images[0]
        
        return np.array(image)
    
    def _enhance_prompt(self, description, frame_number):
        """Enhance prompt with temporal context"""
        return f"{description}, frame {frame_number}, cinematic, detailed, high quality"
```

### Option 2: OpenAI DALL-E 3 Integration
```python
import openai

class DALLE3VideoGenerator:
    def __init__(self, api_key):
        openai.api_key = api_key
    
    def generate_frame(self, scene, frame_number):
        """Generate frame using DALL-E 3"""
        response = openai.Image.create(
            model="dall-e-3",
            prompt=scene['description'],
            size="512x512",
            quality="hd",
            n=1
        )
        
        # Download and convert image
        image_url = response['data'][0]['url']
        # Process and return as numpy array
        return self._download_and_process(image_url)
```

### Option 3: Custom CNN Model Training
```python
import tensorflow as tf
from tensorflow import keras

class CustomCNNGenerator:
    def __init__(self):
        self.model = self._build_cnn_model()
        self.load_weights('pretrained_weights.h5')
    
    def _build_cnn_model(self):
        """Build custom CNN for image generation"""
        inputs = keras.Input(shape=(512,))  # Text embedding
        
        x = keras.layers.Dense(256, activation='relu')(inputs)
        x = keras.layers.Dense(512, activation='relu')(x)
        
        # Reshape to image dimensions
        x = keras.layers.Reshape((16, 16, 2048))(x)
        
        # Transpose convolutions for upsampling
        x = keras.layers.Conv2DTranspose(512, 4, strides=2, padding='same')(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation('relu')(x)
        
        x = keras.layers.Conv2DTranspose(256, 4, strides=2, padding='same')(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation('relu')(x)
        
        x = keras.layers.Conv2DTranspose(128, 4, strides=2, padding='same')(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Activation('relu')(x)
        
        x = keras.layers.Conv2DTranspose(3, 4, strides=2, padding='same')(x)
        outputs = keras.layers.Activation('sigmoid')(x)
        
        model = keras.Model(inputs, outputs)
        return model
    
    def generate_frame(self, text_embedding):
        """Generate frame from text embedding"""
        return self.model.predict(text_embedding[np.newaxis])[0] * 255
```

---

## 🧠 ML/NLP Techniques Explained

### Text Processing
- **Tokenization**: Breaking text into meaningful units
- **Lemmatization**: Reducing words to base form
- **TF-IDF**: Importance weighting of keywords
- **Word Embeddings**: Converting text to numerical vectors

### Neural Network Techniques
- **Convolution Layers**: Extract spatial features (edges, textures)
- **Pooling Layers**: Reduce spatial dimensions, keep important features
- **Batch Normalization**: Stabilize training
- **Transposed Convolution**: Upsampling (image generation)
- **Attention Mechanisms**: Focus on relevant features

### Image Generation
- **Diffusion Models**: Iterative refinement from noise to image
- **GANs**: Generator vs Discriminator adversarial training
- **VAE**: Variational autoencoders for latent space sampling
- **Flow Models**: Probability-based generation

---

## 📝 Usage Examples

### Example 1: Simple Animation
```python
generator = VideoGenerator(width=512, height=512, fps=30)

video = generator.generate_video(
    prompt="A rotating golden sphere with aurora lights spinning around it",
    duration=3.0,
    output_path="rotating_sphere.mp4"
)
```

### Example 2: Story Sequence
```python
story_prompt = """
A young astronaut discovers a new planet. 
The landscape is filled with bioluminescent plants.
The sky turns from deep purple to bright cyan.
The astronaut plants a flag on the alien surface.
"""

generator.generate_video(
    prompt=story_prompt,
    duration=8.0,
    output_path="space_exploration.mp4"
)
```

### Example 3: Abstract Art
```python
abstract_prompt = """
Digital emergence. Geometric fractals blooming from the center.
Colors shifting from deep indigo through cyan to bright gold.
Shapes morphing, rotating, multiplying in hypnotic patterns.
Mathematics made visible. The universe breathing in binary.
"""

generator.generate_video(
    prompt=abstract_prompt,
    duration=6.0,
    output_path="abstract_digital_art.mp4"
)
```

---

## 🔧 Customization Options

### Modify Scene Generation
```python
# Custom scene extraction with more frames
scenes = generator.nlp.extract_scenes(prompt, num_frames=120)  # 5 seconds at 24fps

# Access individual scene data
for scene in scenes:
    print(f"Frame {scene['frame_number']}: {scene['description']}")
    print(f"Effects: {scene['effects']}")
    print(f"Attributes: {scene['attributes']}")
```

### Modify Image Generation
```python
# Custom canvas size
generator.cnn_generator.width = 1024
generator.cnn_generator.height = 1024

# Custom color mapping
generator.cnn_generator.color_map = {
    'neon_pink': (255, 16, 240),
    'cyber_blue': (0, 255, 255),
    # Add more colors
}
```

### Modify Video Output
```python
# Different frame rates
generator.fps = 60  # Smooth slow-motion

# Different duration with same frame count
video = generator.generate_video(
    prompt="Quick flash animation",
    duration=2.0,  # 2 seconds instead of 5
    output_path="fast_animation.mp4"
)
```

---

## 📚 Performance Optimization

### Memory Usage
```python
# Process in batches for large videos
def generate_large_video(prompt, total_frames=600):
    batch_size = 30
    all_frames = []
    
    for batch_start in range(0, total_frames, batch_size):
        batch_end = min(batch_start + batch_size, total_frames)
        # Generate and process batch
        batch_frames = generate_batch(prompt, batch_start, batch_end)
        all_frames.extend(batch_frames)
        
        # Clear memory
        import gc
        gc.collect()
    
    return all_frames
```

### Speed Optimization
```python
# Use multiprocessing for frame generation
from multiprocessing import Pool

def parallel_frame_generation(scenes, num_processes=4):
    with Pool(num_processes) as pool:
        frames = pool.map(generator.cnn_generator.generate_frame, scenes)
    return frames
```

---

## 🎯 Future Enhancements

1. **Real-time Preview**: Live preview during generation
2. **Audio Synthesis**: Generate background music from prompt
3. **Physics Simulation**: Realistic particle and fluid dynamics
4. **3D Rendering**: Convert to 3D scenes with cameras
5. **Style Transfer**: Apply artistic styles to generated videos
6. **Motion Capture**: Smooth transitions using optical flow
7. **Multi-Model Ensemble**: Combine multiple generators
8. **Prompt Optimization**: Automatically enhance prompts for better results

---

## 🐛 Troubleshooting

### Issue: "imageio not found"
**Solution**: 
```bash
pip install imageio
pip install imageio[ffmpeg]
```

### Issue: Memory overflow on large videos
**Solution**: Reduce resolution or process in batches
```python
generator = VideoGenerator(width=256, height=256, fps=24)
```

### Issue: Slow frame generation
**Solution**: Use GPU acceleration with Stable Diffusion or CUDA
```python
# See Advanced Integration section for GPU setup
```

---

## 📄 License & Attribution

This tool combines:
- NumPy: Numerical computing
- PIL: Image processing
- SciPy: Scientific computing
- Imageio: Video writing

---

## 🤝 Contributing

To extend the tool:
1. Add new effects in `CNNImageGenerator._apply_effect()`
2. Add new keyword categories in `NLPProcessor.action_keywords`
3. Implement custom model classes inheriting from base generators

Enjoy creating amazing videos! 🎬✨
