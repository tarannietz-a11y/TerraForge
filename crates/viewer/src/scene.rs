use glam::Mat4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CubeColor {
    Blue,
    Red,
    Green,
    Gold,
    Violet,
    White,
}

impl CubeColor {
    pub fn label(self) -> &'static str {
        match self {
            Self::Blue => "Blau",
            Self::Red => "Rot",
            Self::Green => "Grün",
            Self::Gold => "Gold",
            Self::Violet => "Violett",
            Self::White => "Weiß",
        }
    }

    pub fn rgba(self) -> [f32; 4] {
        match self {
            Self::Blue => [0.12, 0.38, 0.95, 1.0],
            Self::Red => [0.90, 0.12, 0.12, 1.0],
            Self::Green => [0.10, 0.75, 0.32, 1.0],
            Self::Gold => [0.95, 0.62, 0.08, 1.0],
            Self::Violet => [0.55, 0.20, 0.90, 1.0],
            Self::White => [0.90, 0.92, 0.96, 1.0],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveMesh {
    Cube,
}

#[derive(Clone, Debug)]
pub struct SceneObject {
    pub name: String,
    pub mesh: PrimitiveMesh,
    pub transform: Mat4,
    pub color: CubeColor,
    pub visible: bool,
    pub auto_rotate: bool,
}

impl SceneObject {
    pub fn cube(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            mesh: PrimitiveMesh::Cube,
            transform: Mat4::IDENTITY,
            color: CubeColor::Blue,
            visible: true,
            auto_rotate: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub objects: Vec<SceneObject>,
}

impl Scene {
    pub fn playground() -> Self {
        Self {
            objects: vec![SceneObject::cube("Cube")],
        }
    }

    pub fn first_object_mut(&mut self) -> Option<&mut SceneObject> {
        self.objects.first_mut()
    }
}
