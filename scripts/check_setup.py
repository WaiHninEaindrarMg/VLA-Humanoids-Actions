"""Lesson 1: Verify PyTorch (CUDA GPU) and MuJoCo (physics + camera rendering)."""

import mujoco
import torch
import transformers


def main():
    print("=== 1. PyTorch & GPU Check ===")
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU device      : {gpu_name}")
        # Run a quick matrix multiply on the GPU to confirm sm_120 kernels work
        x = torch.randn(512, 512, device="cuda")
        y = x @ x.T
        print(f"GPU tensor test : OK (result mean = {y.mean().item():.4f})")

    print("\n=== 2. MuJoCo Physics & Rendering Check ===")
    print(f"MuJoCo version  : {mujoco.__version__}")
    xml = """
    <mujoco>
      <worldbody>
        <light pos="0 0 3"/>
        <geom type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
        <body pos="0 0 1">
          <freejoint/>
          <geom type="sphere" size="0.2" rgba="0.9 0.2 0.2 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(10):
        mujoco.mj_step(model, data)
    print(f"Physics step    : OK (sphere z = {data.qpos[2]:.4f} m)")

    renderer = mujoco.Renderer(model, height=128, width=128)
    renderer.update_scene(data)
    frame = renderer.render()
    renderer.close()
    print(f"Camera render   : OK (image shape = {frame.shape}, dtype = {frame.dtype})")

    print("\n=== 3. Transformers Check ===")
    print(f"Transformers    : {transformers.__version__}")
    print("\nAll checks passed! Ready for Lesson 2.")


if __name__ == "__main__":
    main()
