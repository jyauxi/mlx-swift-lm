// Copyright © 2026 Apple Inc.

import MLX

/// An error raised when a forward pass returns logits that token selection cannot read.
///
/// A failed MLX operation returns an empty array. When that array becomes the logits,
/// slicing it in Swift would trap before MLX is called. Token selection checks the shape
/// first and stops generation with this error instead:
///
/// - Prefill throws it.
/// - A token iterator records it and its `next()` returns `nil`. ``ChatSession`` throws it
///   from its stream before it records the reply; a caller of the low-level, non-throwing
///   generation loop sees the stream end early.
/// - The guided generation loop throws it.
public enum TokenSelectionError: Error, Sendable, Equatable, CustomStringConvertible {
    /// The logits were empty, not three-dimensional, or shorter than the positions read.
    ///
    /// - Parameters:
    ///   - shape: The shape of the logits the forward pass returned.
    ///   - requiredPositions: How many sequence positions the caller needed to read.
    case malformedLogits(shape: [Int], requiredPositions: Int)

    /// A readable description that names the shape and the positions required.
    public var description: String {
        switch self {
        case .malformedLogits(let shape, let requiredPositions):
            "malformed logits: shape \(shape), need \(requiredPositions) position(s) "
                + "in a non-empty [batch, sequence, vocabulary] array"
        }
    }

    /// Checks that `logits` is a non-empty `[batch, sequence, vocabulary]` array whose
    /// sequence extent covers `positions` positions.
    ///
    /// Reads only the array's shape, so it never evaluates the array.
    package static func validate(_ logits: MLXArray, positions: Int = 1)
        throws(TokenSelectionError)
    {
        let shape = logits.shape
        guard shape.count == 3, shape.allSatisfy({ $0 > 0 }), shape[1] >= positions else {
            throw .malformedLogits(shape: shape, requiredPositions: positions)
        }
    }
}

/// Internal capability for iterators that stop on malformed logits, so the token loop can
/// carry the failure to ``ChatSession``.
protocol TokenSelectionFailureReporting {
    var tokenSelectionFailure: TokenSelectionError? { get }
}
