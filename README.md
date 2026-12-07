# Woomer - Boomer but for wayland

Zoomer application for wayland (linux) inspired by [tsoding's boomer](https://github.com/tsoding/boomer) written in rust.

> **This is a fork** of [coffeeispower/woomer](https://github.com/coffeeispower/woomer)
> with fixes for HiDPI / fractionally-scaled outputs and multi-monitor setups.
> See [Fork fixes](#fork-fixes) below.

## Fork fixes

This fork carries the following fixes on top of upstream:

- Correct fullscreen capture on fractionally-scaled outputs (e.g. 1.25/1.5 scaling).
- Fixed spotlight and pan alignment on scaled outputs (the flashlight and the
  dragged image now track the cursor correctly).
- Fixed fullscreen coverage so the zoom surface spans the whole scaled output.
- Fixed the cursor-spotlight bug on Hyprland and smoothed the spotlight transition.
- Fixed image stitching and per-monitor image selection in multi-monitor setups.
- Fixed the first-frame glitch on startup.
- Dropped `libwayshot` in favour of a built-in `wlr-screencopy` capture.
- Output size comes from Wayland and Hyprland's IPC replies are parsed
  leniently, so a Hyprland upgrade that reshapes them no longer breaks scaling.

## Controls

| Control                                                   | Description                                  |
|-----------------------------------------------------------|----------------------------------------------|
| Right Click, <kbd>ESC</kbd>, <kbd>A</kbd> or <kbd>Q</kbd> | Quit the application.                        |
| <kbd>R</kbd>                                              | Reload the shaders (only for Developer mode) |
| Hold <kbd>CTRL</kbd>                                      | Enable flashlight effect.                    |
| Drag with left mouse button                               | Move the image around.                       |
| Drag with middle mouse button                             | Draw a fading freehand stroke.               |
| Click middle mouse button                                 | Drop a fading pointer dot.                   |
| Scroll wheel                                              | Zoom in/out.                                 |
| <kbd>Ctrl</kbd> + <kbd>SHIFT</kbd> + Scroll wheel         | Change the radius of the flashlight.         |

## HiDPI Displays
woomer is a native Wayland client: it draws the capture the compositor supplies
(normally the output's full resolution) across whatever framebuffer the
compositor gives its window, so scaled outputs need no extra configuration.

Earlier versions of this README asked Hyprland users to set
`xwayland { force_zero_scaling = true }` and `GDK_SCALE`. Those only affect
XWayland and GTK applications; woomer does not read them.

## Building

Dependencies:

- cmake
- clang (for compiling raylib)
- glfw (for fullscreening)
- libclang (for bindgen)
- pkg-config
- rust
- wayland-client

For normal use, build the optimized release binary:

```sh
cargo build --release
```

However if you want hot reloading of the spotlight shader you can add the `dev` feature:

```sh
cargo build --release -F dev
```

## Installing using the Nix flake

You can also install woomer using the nix flake:

```nix
# flake.nix
{
  inputs = {
    woomer.url = "github:sbulav/woomer";
    # .....
  }
  # ....
}
```

After that, you can just install it

```nix
{inputs, system, ...}:
{
  home.packages = [
    inputs.woomer.packages.${system}.default
    # ....
  ];
  # ....
}
```
