use glam::{Mat4, Vec3};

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
    Rock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialKind {
    Standard,
    Granite,
}

#[derive(Clone, Debug)]
pub struct SceneObject {
    pub name: String,
    pub mesh: PrimitiveMesh,
    pub material: MaterialKind,
    pub transform: Mat4,
    pub color: CubeColor,
    pub visible: bool,
}

impl SceneObject {
    pub fn cube(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            mesh: PrimitiveMesh::Cube,
            material: MaterialKind::Standard,
            transform: Mat4::IDENTITY,
            color: CubeColor::Blue,
            visible: true,
        }
    }

    pub fn rock(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            mesh: PrimitiveMesh::Rock,
            material: MaterialKind::Granite,
            transform: Mat4::IDENTITY,
            color: CubeColor::White,
            visible: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub objects: Vec<SceneObject>,
}

impl Scene {
    pub fn playground() -> Self {
        let mut cube = SceneObject::cube("Cube");
        cube.transform = Mat4::from_translation(Vec3::new(-1.45, -0.08, 0.0))
            * Mat4::from_scale(Vec3::splat(0.78));

        let mut rock = SceneObject::rock("Granitfelsen");
        rock.transform = Mat4::from_translation(Vec3::new(1.35, -0.10, 0.0))
            * Mat4::from_scale(Vec3::splat(1.12));

        Self {
            objects: vec![cube, rock],
        }
    }

    pub fn first_object_mut(&mut self) -> Option<&mut SceneObject> {
        self.objects.first_mut()
    }
}
