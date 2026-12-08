import XCTest
@testable import ToshLLM

/// The chat drives one instance at a time: the active one. These cover the two
/// things that decide which one it is, the remembered position and the settings
/// an added instance carries.
final class ActiveInstanceTests: XCTestCase {
    /// The remembered position points at the same instance after a relaunch, and a
    /// position that no longer exists falls back to the first instance.
    @MainActor func testRestoredActiveIndexKeepsTheRememberedInstance() {
        XCTAssertEqual(ServerManager.restoredActiveIndex(stored: 2, count: 3), 2)
        XCTAssertEqual(ServerManager.restoredActiveIndex(stored: 1, count: 2), 1)
        // the first instance is the default: nothing to restore
        XCTAssertEqual(ServerManager.restoredActiveIndex(stored: 0, count: 3), 0)
        // an instance that is gone (removed, or never added) leaves the default
        XCTAssertEqual(ServerManager.restoredActiveIndex(stored: 5, count: 3), 0)
        XCTAssertEqual(ServerManager.restoredActiveIndex(stored: -1, count: 3), 0)
    }

    /// An added instance carries its own port and model: the chat talks to that
    /// port and shows that model, not the global ones of the default instance.
    @MainActor func testAddedInstanceCarriesItsOwnPortAndModel() {
        let controller = ServerController()
        var profile = ServerSettings.fromDefaults().makeProfile(name: "Second")
        profile.port = 8123
        profile.modelPath = "/models/second.gguf"
        controller.profile = profile

        let settings = controller.effectiveSettings()
        XCTAssertEqual(settings.port, 8123)
        XCTAssertEqual(settings.modelPath, "/models/second.gguf")
        // the default instance keeps following the global settings
        let primary = ServerController()
        XCTAssertEqual(primary.effectiveSettings().port, ServerSettings.fromDefaults().port)
    }
}
