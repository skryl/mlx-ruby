# frozen_string_literal: true

require_relative "arguments"
require_relative "tree"

module MLX
  module Utils
    module_function

    def tree_container(value)
      defined?(MLX::NN::Module) && value.is_a?(MLX::NN::Module) ? value.state : value
    end
    private_class_method :tree_container

    def tree_child(tree, key)
      tree = Tree.sequence(tree_container(tree))
      tree.is_a?(Hash) || tree.is_a?(Array) ? tree.fetch(key) : tree[key]
    end
    private_class_method :tree_child

    def tree_map(fn, tree, *rest, is_leaf: nil)
      if !is_leaf.nil? && is_leaf.call(tree)
        return fn.call(tree, *rest)
      end

      tree = tree_container(tree)
      sequence = Tree.sequence(tree)
      if sequence.is_a?(Array)
        children = sequence.each_with_index.map do |child, i|
          tree_map(fn, child, *(rest.map { |r| tree_child(r, i) }), is_leaf: is_leaf)
        end
        return Tree.rebuild(tree.class, children)
      end

      if tree.is_a?(Hash)
        return tree.each_with_object({}) do |(k, child), out|
          out[k] = tree_map(fn, child, *(rest.map { |r| tree_child(r, k) }), is_leaf: is_leaf)
        end
      end

      fn.call(tree, *rest)
    end

    def tree_map_with_path(fn, tree, *rest, is_leaf: nil, path: nil)
      if !is_leaf.nil? && is_leaf.call(tree)
        return fn.call(path, tree, *rest)
      end

      tree = tree_container(tree)
      sequence = Tree.sequence(tree)
      if sequence.is_a?(Array)
        children = sequence.each_with_index.map do |child, i|
          next_path = path.nil? || path.empty? ? i.to_s : "#{path}.#{i}"
          tree_map_with_path(fn, child, *(rest.map { |r| tree_child(r, i) }), is_leaf: is_leaf, path: next_path)
        end
        return Tree.rebuild(tree.class, children)
      end

      if tree.is_a?(Hash)
        return tree.each_with_object({}) do |(k, child), out|
          next_path = path.nil? || path.empty? ? k.to_s : "#{path}.#{k}"
          out[k] = tree_map_with_path(
            fn,
            child,
            *(rest.map { |r| tree_child(r, k) }),
            is_leaf: is_leaf,
            path: next_path
          )
        end
      end

      fn.call(path, tree, *rest)
    end

    def tree_flatten(tree, prefix: "", is_leaf: nil, destination: nil)
      destination = [] if destination.nil?
      unless destination.is_a?(Array) || destination.is_a?(Hash)
        raise ArgumentError, "destination must be an Array, Hash, or nil"
      end

      add = if destination.is_a?(Array)
        ->(k, v) { destination << [k, v] }
      else
        ->(k, v) { destination[k] = v }
      end

      recurse = lambda do |node, current|
        if !is_leaf.nil? && is_leaf.call(node)
          add.call(current[1..].to_s, node)
          next
        end

        node = Tree.sequence(tree_container(node))
        if node.is_a?(Array)
          node.each_with_index do |child, i|
            key = "#{current}.#{i}"
            recurse.call(child, key)
          end
        elsif node.is_a?(Hash)
          node.each do |k, child|
            key = "#{current}.#{k}"
            recurse.call(child, key)
          end
        else
          add.call(current[1..].to_s, node)
        end
      end

      recurse.call(tree, prefix.to_s)
      destination
    end

    def tree_unflatten(tree)
      tree = tree_container(tree)
      items = if tree.is_a?(Hash)
        tree.to_a
      elsif tree.is_a?(Array)
        tree
      else
        raise ArgumentError, "tree must be an Array of pairs or Hash"
      end

      if items.length == 1 && items[0][0].to_s.empty?
        return items[0][1]
      end

      children = Hash.new { |h, k| h[k] = [] }
      items.each do |key, value|
        current, _, rest = key.to_s.partition(".")
        children[current] << [rest, value]
      end

      # Preserve the original spelling of numeric keys. If two spellings
      # address the same slot (e.g. "1" and "01"), this must remain a Hash.
      indices = children.keys.to_h { |key| [Integer(key, 10, exception: false), key] }
      if !indices.key?(nil) && indices.length == children.length
        out = []
        indices.sort.each do |idx, key|
          out << {} while out.size < idx
          out << tree_unflatten(children.fetch(key))
        end
        return out
      end

      children.each_with_object({}) do |(k, pairs), out|
        out[k] = tree_unflatten(pairs)
      end
    end

    def tree_reduce(fn, tree, initializer = nil, is_leaf: nil)
      if !is_leaf.nil? && is_leaf.call(tree)
        return initializer.nil? ? tree : fn.call(initializer, tree)
      end

      acc = initializer
      tree = Tree.sequence(tree_container(tree))
      if tree.is_a?(Array)
        tree.each { |item| acc = tree_reduce(fn, item, acc, is_leaf: is_leaf) }
      elsif tree.is_a?(Hash)
        tree.each_value { |item| acc = tree_reduce(fn, item, acc, is_leaf: is_leaf) }
      else
        return acc.nil? ? tree : fn.call(acc, tree)
      end
      acc
    end

    def tree_merge(tree_a, tree_b, merge_fn: nil)
      tree_a = tree_container(tree_a)
      tree_b = tree_container(tree_b)
      empty_a = (tree_a.is_a?(Array) || tree_a.is_a?(Hash)) && tree_a.empty?
      empty_b = (tree_b.is_a?(Array) || tree_b.is_a?(Hash)) && tree_b.empty?
      if empty_a && empty_b
        raise ArgumentError, "Cannot merge #{tree_a.class} with #{tree_b.class}" unless tree_a.class == tree_b.class

        return tree_a.class.new
      end

      tree_a = nil if empty_a
      tree_b = nil if empty_b

      return tree_b if tree_a.nil? && !tree_b.nil?
      return tree_a if !tree_a.nil? && tree_b.nil?

      a = Tree.sequence(tree_a)
      b = Tree.sequence(tree_b)
      if a.is_a?(Array) && b.is_a?(Array)
        children = Array.new([a.length, b.length].max) do |i|
          tree_merge(a[i], b[i], merge_fn: merge_fn)
        end
        return Tree.rebuild(tree_a.class, children)
      end

      if tree_a.is_a?(Hash) && tree_b.is_a?(Hash)
        keys = tree_a.keys | tree_b.keys
        return keys.each_with_object({}) do |k, out|
          out[k] = tree_merge(tree_a[k], tree_b[k], merge_fn: merge_fn)
        end
      end

      if merge_fn.nil?
        raise ArgumentError, "merge_fn required when merging leaf values"
      end
      merge_fn.call(tree_a, tree_b)
    end

    Arguments.functions(self, :tree_map, :tree_map_with_path, inputs: %i[fn tree])
    Arguments.functions(self, :tree_merge, :tree_flatten, :tree_unflatten, :tree_reduce)
  end
end
