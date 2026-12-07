--------------------------------------------------------------------------------
-- UnBARable Replay Cycler
--
-- Used by python/scripts/train_with_replays.py. Plays the replays of a
-- training engine one after another in ONE window: when a replay is over, the
-- widget loads the next one with Spring.Reload(script), which restarts the
-- game inside the running process instead of closing the window.
--
-- The widget only acts in a viewer, i.e. when the engine's write directory
-- contains unbarable_replay_viewer/viewer.txt. Everywhere else (normal games,
-- training engines) it does nothing.
--
-- The Python script writes the startscript of the newest finished replay to
-- unbarable_replay_viewer/next_script.txt. The widget deletes that file when
-- it loads it, so the same replay is never played twice: until the training
-- engine has written a newer replay, the viewer stays on the finished game.
--
-- Must live in the game (BAR.sdd/luaui/Widgets/): widgets from the user
-- directory are sandboxed and may not call Spring.Reload.
--------------------------------------------------------------------------------

local widget = widget ---@type Widget

function widget:GetInfo()
	return {
		name    = "UnBARable Replay Cycler",
		desc    = "Plays the newest training replay after the current one, without closing the window",
		author  = "UnBARableAI",
		date    = "2026",
		license = "GPLv2",
		layer   = 0,
		enabled = true,
	}
end

local VIEWER_MARKER = "unbarable_replay_viewer/viewer.txt"
local NEXT_SCRIPT   = "unbarable_replay_viewer/next_script.txt"

-- Real seconds between the end of a replay and loading the next one.
local END_DELAY = 3.0
-- A replay whose game frame has not advanced for this many real seconds
-- (while not paused) is treated as over, in case no GameOver arrives.
-- Only counted once the game has started: before that the frame stays 0
-- while the replay is still loading or in its pregame phase.
local STALL_TIMEOUT = 30.0
-- Seconds between two looks for next_script.txt.
local POLL_INTERVAL = 0.5

local spGetTimer     = Spring.GetTimer
local spDiffTimers   = Spring.DiffTimers
local spGetGameFrame = Spring.GetGameFrame
local spGetGameSpeed = Spring.GetGameSpeed
local spEcho         = Spring.Echo

local replayOverAt   -- timer when the replay ended, nil while it runs
local gameStarted = false
local lastFrame = -1
local lastFrameAt
local lastPollAt
local reloading = false

local function log(message)
	spEcho("[ReplayCycler] " .. message)
end

local function isViewer()
	return VFS.FileExists(VIEWER_MARKER, VFS.RAW)
end

function widget:Initialize()
	if not isViewer() or not Spring.IsReplay() then
		widgetHandler:RemoveWidget()
		return
	end

	-- BAR's Autoquit closes the game 12 s after GameOver: the window has
	-- to stay open while the next replay is not written yet.
	local ok, err = pcall(function()
		widgetHandler:DisableWidget("Autoquit")
	end)

	if not ok then
		log("could not disable Autoquit: " .. tostring(err))
	end

	lastFrameAt = spGetTimer()
	lastPollAt = spGetTimer()
	log("viewer mode active")
end

local function markReplayOver(reason)
	if replayOverAt == nil then
		replayOverAt = spGetTimer()
		log(
			"replay over (" .. reason .. ") at frame "
			.. tostring(spGetGameFrame())
			.. ", waiting for the next one"
		)
	end
end

function widget:GameStart()
	gameStarted = true
	log("game started at frame " .. tostring(spGetGameFrame()))
end

function widget:GameOver()
	if not gameStarted then
		log(
			"ignored GameOver before the game started (frame "
			.. tostring(spGetGameFrame()) .. ")"
		)
		return
	end

	markReplayOver("GameOver")
end

local function loadNextReplay()
	local script = VFS.LoadFile(NEXT_SCRIPT, VFS.RAW)

	if script == nil or script == "" then
		return
	end

	local absolutePath = VFS.GetFileAbsolutePath(NEXT_SCRIPT, VFS.RAW)

	if absolutePath ~= nil then
		os.remove(absolutePath)
	end

	reloading = true
	log("loading the next replay")
	Spring.Reload(script)
end

function widget:Update()
	if reloading then
		return
	end

	local now = spGetTimer()

	if replayOverAt == nil then
		local frame = spGetGameFrame()
		local _, _, paused = spGetGameSpeed()

		if frame > 0 and not gameStarted then
			gameStarted = true
			log("game running, frame " .. tostring(frame))
		end

		if frame ~= lastFrame or paused or not gameStarted then
			lastFrame = frame
			lastFrameAt = now
		elseif spDiffTimers(now, lastFrameAt) > STALL_TIMEOUT then
			markReplayOver("no new frames")
		end

		return
	end

	if spDiffTimers(now, replayOverAt) < END_DELAY then
		return
	end

	if spDiffTimers(now, lastPollAt) < POLL_INTERVAL then
		return
	end

	lastPollAt = now
	loadNextReplay()
end
