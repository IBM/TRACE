/*
Copyright IBM Corp. All Rights Reserved.

SPDX-License-Identifier: Apache-2.0
*/

#ifndef UTILS_INTERVAL_H
#define UTILS_INTERVAL_H

#include <ghl/cereal/forward_decl.h>
#include <compare>
#include <cstdint>
#include <map>
#include <vector>
#include "errors.h"
#include "latency.h"

/**
 * @struct Interval
 * @brief Represents a time interval with start and end points.
 *
 * Interval provides utility functions for comparing and analyzing relationships
 * between time intervals, including overlap detection, containment checks, and
 * relative positioning. Used throughout TRACE for scheduling, resource occupancy
 * tracking, and timing analysis.
 *
 * @par Usage
 * Intervals are used to represent job execution times, resource occupancy
 * periods, and transfer durations in the scheduling system.
 */
struct Interval {
  latency_t start_ = -1;  ///< Start time of the interval
  latency_t end_ = -1;    ///< End time of the interval

  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar) {
    ar(start_, end_);
  }

 public:
  /**
   * @brief Gets the start time of the interval.
   * @return Start time.
   */
  latency_t start() const { return start_; }

  /**
   * @brief Gets the end time of the interval.
   * @return End time.
   */
  latency_t end() const { return end_; }

  /**
   * @brief Sets the start time of the interval.
   * @param _s New start time.
   */
  void start(latency_t _s) { start_ = _s; }

  /**
   * @brief Sets the end time of the interval.
   * @param _e New end time.
   */
  void end(latency_t _e) { end_ = _e; }

  /**
   * @brief Calculates the length of the interval.
   * @return Duration (end - start).
   */
  latency_t length() const { return end_ - start_; }

  /**
   * @brief Checks if this interval ends strictly before another begins.
   * @param otherInterval The interval to compare against.
   * @return True if this.end < other.start.
   */
  bool lt(const Interval& otherInterval) const { return end_ < otherInterval.start_; }

  /**
   * @brief Checks if this interval ends at or before another begins.
   * @param otherInterval The interval to compare against.
   * @return True if this.end <= other.start.
   */
  bool lte(const Interval& otherInterval) const { return end_ <= otherInterval.start_; }

  /**
   * @brief Checks if this interval starts strictly after another ends.
   * @param otherInterval The interval to compare against.
   * @return True if this.start > other.end.
   */
  bool gt(const Interval& otherInterval) const { return start_ > otherInterval.end_; }

  /**
   * @brief Checks if this interval starts at or after another ends.
   * @param otherInterval The interval to compare against.
   * @return True if this.start >= other.end.
   */
  bool gte(const Interval& otherInterval) const { return start_ >= otherInterval.end_; }

  /**
   * @brief Checks if this interval completely contains another.
   * @param otherInterval The interval to check.
   * @return True if other is fully within this interval.
   */
  inline bool encompasses(const Interval& otherInterval) const { return start_ <= otherInterval.start_ && end_ >= otherInterval.end_; }

  /**
   * @brief Checks if this interval is completely contained by another.
   * @param otherInterval The interval to check.
   * @return True if this is fully within other interval.
   */
  inline bool encompassed(const Interval& otherInterval) const { return start_ >= otherInterval.start_ && end_ <= otherInterval.end_; }

  /**
   * @brief Checks if this interval overlaps the front of another.
   *
   * Returns true if this interval starts before and extends into the other interval.
   *
   * @param otherInterval The interval to check.
   * @return True if this overlaps the beginning of other.
   */
  inline bool overlapsFront(const Interval& otherInterval) const { return start_ < otherInterval.start_ && end_ >= otherInterval.start_; }

  /**
   * @brief Checks if this interval overlaps the back of another.
   *
   * Returns true if this interval starts within and extends past the other interval.
   *
   * @param otherInterval The interval to check.
   * @return True if this overlaps the end of other.
   */
  inline bool overlapsBack(const Interval& otherInterval) const { return start_ <= otherInterval.end_ && end_ > otherInterval.end_; }

  /**
   * @brief Checks if this interval has any overlap with another.
   * @param otherInterval The interval to check.
   * @return True if the intervals intersect in any way.
   */
  inline bool intersects(const Interval& otherInterval) const {
    return encompassed(otherInterval) || overlapsFront(otherInterval) || overlapsBack(otherInterval);
  }

  /**
   * @brief Computes the overlapping portion of two intervals.
   * @param otherInterval The interval to compute overlap with.
   * @return Interval representing the overlap, or (0,0) if no overlap.
   */
  inline Interval overlapInterval(const Interval& otherInterval) const {
    if (encompassed(otherInterval))
      return Interval(start_, end_);
    if (encompasses(otherInterval))
      return Interval(otherInterval);
    if (overlapsFront(otherInterval))
      return Interval(otherInterval.start_, end_);
    if (overlapsBack(otherInterval))
      return Interval(start_, otherInterval.end_);
    return Interval(0, 0);
  }

  /**
   * @brief Three-way comparison operator for interval ordering.
   * @param other The interval to compare against.
   * @return Comparison result based on start and end times.
   */
  auto operator<=>(const Interval& other) const = default;

  /**
   * @brief Default constructor creating a zero-length interval at time 0.
   */
  Interval() : start_(0), end_(0) {};

  /**
   * @brief Constructs an interval with specified start and end times.
   * @param _s Start time.
   * @param _e End time.
   */
  Interval(latency_t _s, latency_t _e) : start_(_s), end_(_e) {}
};

/**
 * @brief Tracks a map of intervals with an attached key that created that interval.
 *
 * @note This class is currently unused in the codebase. The actual interval tracking
 * uses std::multiset<Interval> directly via ResourceNode::occupancyIntervals() and
 * InterconnectEdge::occupancyIntervals().
 */
template <typename keyType>
class IntervalMap {
  std::map<keyType, Interval> intervals;    // Map of intervals indexed by their creator
  std::vector<Interval> ordered_intervals;  // Vector of merged and ordered intervals from intervals for fast searching
  latency_t latest_end = -1;
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& ar) {
    ar(intervals, ordered_intervals);
  }

  /**
   * @brief Insert a new interval into a list of ordered intervals.
   *
   * @param interval The interval to be inserted.
   * @param merge If true, adjacent intervals are merged; if false, they remain separate.
   */
  void insertOrderedInterval(const Interval& interval, bool merge = false) {
    if (ordered_intervals.empty()) {
      // This is the first interval
      ordered_intervals.push_back(interval);
      return;
    }
    // Check if interval comes at beginning or end of vector
    if (ordered_intervals.back().end() == interval.start() && merge) {
      // This interval is after and adjacent to the last stored interval, and we want to merge them
      ordered_intervals.back().end(interval.end());
      return;
    } else if (ordered_intervals.back().end() <= interval.start()) {
      // This interval is after the last stored interval, or adjacent but we don't want to merge them
      ordered_intervals.push_back(interval);
      return;
    } else if (ordered_intervals.begin()->start() == interval.end() && merge) {
      // This interval is before and adjacent to the first stored interval, and we want to merge them
      ordered_intervals.begin()->start(interval.start());
      return;
    } else if (ordered_intervals.begin()->start() >= interval.end()) {
      // This interval is before the first stored interval, or adjacent but we don't want to merge them
      ordered_intervals.insert(ordered_intervals.begin(), interval);
      return;
    }

    // Look through vector of intervals in reverse for where to insert this interval
    for (auto it = ordered_intervals.rbegin(); it != ordered_intervals.rend(); ++it) {
      auto rnext_interval = std::next(it);  // The interval that starts before this interval
      if (!(rnext_interval->lte(interval) && it->gte(interval))) {
        continue;
      }
      if (rnext_interval->end() == interval.start()) {
        // This interval is adjacent to the previous interval
        if (it->start() != interval.end()) {
          // This interval is not adjacent to the next interval
          rnext_interval->end(interval.end());
          return;
        } else {
          // This interval is also adjacent to the next interval; combine intervals
          rnext_interval->end(it->end());
          auto fit = (it == ordered_intervals.rend()) ? it.base() : (it + 1).base();
          ordered_intervals.erase(fit);
          return;
        }
      } else if (it->start() == interval.end()) {
        // This interval is adjacent to the next interval. It can't be adjacent to the previous interval
        it->start(interval.start());
        return;
      } else {
        // This interval is between two intervals but not adjacent; insert
        auto fit = (it == ordered_intervals.rend()) ? it.base() : (it + 1).base();
        ordered_intervals.insert(fit, Interval(interval.start(), interval.end()));
        return;
      }
    }
  }

 public:
  IntervalMap() = default;

  /**
   * @brief Inserts an interval associated with a key.
   *
   * @param key The key identifying the creator of this interval.
   * @param interval The interval to insert.
   errors::Key If the key already exists.
   * @throws std::range_error If the interval has no end time and the resource is already occupied indeterminately.
   */
  void insertInterval(const keyType& key, Interval interval) {
    if (intervals.contains(key))
      throw errors::Key("Key already exists");
    if (interval.end() == -1 && ordered_intervals.back().end() == -1)
      throw std::range_error(
          "Incoming interval has no end time, but resource currently occupied indeterminately, so interval cannot be scheduled.");

    intervals.try_emplace(key, interval);
    insertOrderedInterval(interval);
  }

  /**
   * @brief Finds the earliest free time slot that can accommodate the given interval.
   *
   * Searches through existing intervals to find a gap where the requested interval
   * can fit, or returns a slot after all existing intervals.
   *
   * @param interval The interval to find a slot for.
   * @return An Interval representing the earliest available slot with the same length,
   *         or (-1, -1) if scheduling is not possible due to indeterminate end times.
   */
  Interval findFreeSlot(const Interval& interval) const {
    // If both the incoming interval and the last end time are -1, we can't know
    // when the incoming interval will be able to run so we can't schedule it yet
    if (interval.end() == -1 && ordered_intervals.back().end() == -1) {
      return Interval(-1, -1);
    }
    // If the incoming interval doesn't have a defined end time, we have to
    // schedule at the end of the interval map last
    if (interval.end() == -1) {
      return Interval(ordered_intervals.back().end(), -1);
    }
    // Search in reverse over the ordered intervals to find the first free
    // slot that the incoming interval can fit into.
    for (auto it = ordered_intervals.rbegin(); it != ordered_intervals.rend(); ++it) {
      auto rnext_interval = std::next(it);  // The interval that starts before this interval
      // If this is the first interval, or we have reached an interval that ends before the
      // incoming interval starts, we have failed to find a slot, so return the last end time
      if (rnext_interval == ordered_intervals.rend() || rnext_interval->end() >= interval.start())
        return Interval(ordered_intervals.back().end(), ordered_intervals.back().end() + interval.length());
      // The start time is the max of the previous interval's end time and the incoming interval's start time
      latency_t start = std::max(rnext_interval->end(), interval.start());
      // If the incoming interval fits into the free slot, return the earliest interval it can fit in
      if (start <= interval.start() && it->gte(interval)) {
        return Interval(start, start + interval.length());
      }
    }
    // One of the above conditions should hold true
    throw errors::NotImplemented("Should not reach this line in findFreeSlot");
  }
  const std::vector<Interval>& get_ordered_intervals() const { return ordered_intervals; }
};

#endif