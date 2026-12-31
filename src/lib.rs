// ============================================================================
// VERSORC-MATH: CLIFFORD GEOMETRIC ALGEBRA & VERSOR OPERATORS ENGINE
// License: Apache-2.0
// ============================================================================

#[cfg(feature = "audit")]
pub mod audit;
pub mod blade;
pub mod cayley_klein;
pub mod cga;
pub mod dod;
pub mod gpu;
pub mod kernels;
pub mod latent_geometry;
pub mod lattice;
pub mod manifold_grid;
pub mod multivector;
pub mod pga;
pub mod poincare;
#[cfg(feature = "python")]
pub mod python;
pub mod quantization;
pub mod reduction;
pub mod rotor_basis;
#[cfg(feature = "serde")]
pub mod serde_interop;
pub mod signature;
pub mod sp2;
pub mod spectral_field;
pub mod sta;
pub mod stat_manifold;
pub mod versor;

pub use blade::Blade;
pub use cayley_klein::*;
pub use cga::*;
pub use dod::*;
pub use gpu::shaders::*;
pub use gpu::universal::*;
#[cfg(feature = "vulkan")]
pub use gpu::vulkan::*;
pub use kernels::*;
pub use latent_geometry::*;
pub use lattice::{
    E8Lattice, E8LatticeCodebook, EisensteinA3Lattice, E8_CODEBOOK_SIZE, E8_DIMENSION,
    E8_NUM_CENTROIDS, E8_NUM_ROOTS, EISENSTEIN_DIMENSION, EISENSTEIN_KISSING_NUMBER,
};
pub use manifold_grid::*;
pub use multivector::{Cl2, Cl3, ClCGA3D, ClHamilton, ClMinkowski, ClPGA3D, Multivector};
pub use pga::*;
pub use poincare::{CayleyKleinSpace, PoincarePoint, PoincarePoint64};
pub use quantization::*;
pub use reduction::CartanDieudonneDecomposer;
pub use rotor_basis::*;
pub use signature::{
    MetricSignature, SignatureCGA3D, SignatureEuclidean2D, SignatureEuclidean3D,
    SignatureHamilton2D, SignatureMinkowski, SignaturePGA3D,
};
pub use sp2::*;
pub use spectral_field::*;
pub use sta::*;
pub use stat_manifold::*;
pub use versor::{
    DualQuaternion, DyadicWalshVersor, HouseholderChain, HouseholderVersor, PlanarRotor,
    PlanarSpinorBank, Quaternion, VersorAction,
};

pub mod prelude {
    pub use crate::blade::Blade;
    pub use crate::cayley_klein::*;
    pub use crate::cga::*;
    pub use crate::dod::*;
    pub use crate::gpu::shaders::*;
    pub use crate::gpu::universal::*;
    #[cfg(feature = "vulkan")]
    pub use crate::gpu::vulkan::*;
    pub use crate::kernels::*;
    pub use crate::latent_geometry::*;
    pub use crate::lattice::*;
    pub use crate::manifold_grid::*;
    pub use crate::multivector::*;
    pub use crate::pga::*;
    pub use crate::poincare::*;
    pub use crate::quantization::*;
    pub use crate::reduction::*;
    pub use crate::rotor_basis::*;
    pub use crate::signature::*;
    pub use crate::sp2::*;
    pub use crate::spectral_field::*;
    pub use crate::sta::*;
    pub use crate::stat_manifold::*;
    pub use crate::versor::*;
}
