//! # Cuboid Segmentation
//!
//! This is a full pipeline excluding visualization
//! and testing for segmenting cuboids in in cloud points.
//! It does not include colour in its segmentations

pub fn add(left: u64, right: u64) -> u64 {
    left + right
}

pub mod cuboid;
pub mod pipeline;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
}
