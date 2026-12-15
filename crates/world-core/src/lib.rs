//! TerraForge World Core
//!
//! Dieses Modul enthält ausschließlich geografische
//! Datenstrukturen und Weltkoordinaten.
//!
//! Es besitzt keinerlei Abhängigkeiten von Grafik-APIs.

/// Grundlegender Seed einer Welt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorldSeed(u64);

impl WorldSeed {
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn value(self) -> u64 {
        self.0
    }
}

/// Zweidimensionale Weltposition in Metern.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldPosition {
    pub x: f64,
    pub z: f64,
}

impl WorldPosition {
    pub const fn new(x: f64, z: f64) -> Self {
        Self { x, z }
    }
}

/// Adresse eines Terrain-Chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkCoord {
    pub x: i64,
    pub z: i64,
}

impl ChunkCoord {
    pub const fn new(x: i64, z: i64) -> Self {
        Self { x, z }
    }

    /// Ermittelt den Chunk einer absoluten Weltposition.
    ///
    /// Negative Koordinaten werden korrekt behandelt.
    /// Ungültige Eingaben liefern None.
    pub fn from_position(position: WorldPosition, chunk_size: f64) -> Option<Self> {
        if !chunk_size.is_finite()
            || chunk_size <= 0.0
            || !position.x.is_finite()
            || !position.z.is_finite()
        {
            return None;
        }

        let x = (position.x / chunk_size).floor();
        let z = (position.z / chunk_size).floor();

        Some(Self {
            x: floor_to_i64(x)?,
            z: floor_to_i64(z)?,
        })
    }
}

/// Begrenzter geografischer Bereich.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldBounds {
    pub min_x: f64,
    pub min_z: f64,
    pub max_x: f64,
    pub max_z: f64,
}

impl WorldBounds {
    pub fn new(min_x: f64, min_z: f64, max_x: f64, max_z: f64) -> Option<Self> {
        if !min_x.is_finite()
            || !min_z.is_finite()
            || !max_x.is_finite()
            || !max_z.is_finite()
            || min_x > max_x
            || min_z > max_z
        {
            return None;
        }

        Some(Self {
            min_x,
            min_z,
            max_x,
            max_z,
        })
    }

    pub fn contains(&self, position: WorldPosition) -> bool {
        position.x >= self.min_x
            && position.x <= self.max_x
            && position.z >= self.min_z
            && position.z <= self.max_z
    }
}

fn floor_to_i64(value: f64) -> Option<i64> {
    if !value.is_finite() || value < i64::MIN as f64 || value >= i64::MAX as f64 {
        return None;
    }

    Some(value as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_is_reproducible() {
        let a = WorldSeed::new(42);
        let b = WorldSeed::new(42);

        assert_eq!(a, b);
    }

    #[test]
    fn positive_chunk_coordinates() {
        let position = WorldPosition::new(300.0, 100.0);

        let chunk = ChunkCoord::from_position(position, 256.0).unwrap();

        assert_eq!(chunk, ChunkCoord::new(1, 0));
    }

    #[test]
    fn negative_chunk_coordinates() {
        let position = WorldPosition::new(-1.0, -300.0);

        let chunk = ChunkCoord::from_position(position, 256.0).unwrap();

        assert_eq!(chunk, ChunkCoord::new(-1, -2));
    }

    #[test]
    fn invalid_chunk_size_is_rejected() {
        let position = WorldPosition::new(0.0, 0.0);

        assert!(ChunkCoord::from_position(position, 0.0).is_none());
    }

    #[test]
    fn bounds_contain_position() {
        let bounds = WorldBounds::new(0.0, 0.0, 100.0, 100.0).unwrap();

        assert!(bounds.contains(WorldPosition::new(50.0, 50.0)));
        assert!(!bounds.contains(WorldPosition::new(150.0, 50.0)));
    }
}
